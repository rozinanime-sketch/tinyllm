//! Цикл обучения: батчи, AdamW, расписание lr, оценка на val, примеры текста, чекпоинты.

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use tl_model::Model;
use tl_nn::{clip_grad_norm, cosine_lr, AdamW, AdamWConfig, Module};
use tl_tensor::Rng;
use tl_tokenizer::Tokenizer;

use crate::data::Batches;
use crate::resume::save_state;
use crate::sample::{generate, Sampler};
use crate::Result;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch: usize,
    /// Сколько батчей складывать в один шаг оптимизатора (эффективный батч = batch · accum).
    pub accum: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup: usize,
    pub weight_decay: f32,
    /// Максимальная норма градиента (0 — без отсечения).
    pub clip: f32,
    pub log_every: usize,
    /// Как часто считать val loss, показывать пример текста и сохранять веса.
    pub eval_every: usize,
    pub eval_batches: usize,
    pub sample_prompt: String,
    pub sample_tokens: usize,
    pub out_dir: PathBuf,
    pub seed: u64,
    /// Умножение матриц в fp16 на видеокарте (с масштабированием loss, см. [`LossScale`]).
    pub fp16: bool,
    /// Файл состояния (`train-state.bin` прогона): моменты AdamW, счётчик шага и лучший val.
    /// Продолжает прерванный прогон без перезапуска расписания.
    pub resume_state: Option<PathBuf>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            steps: 2000,
            batch: 16,
            accum: 1,
            lr: 1e-3,
            min_lr: 1e-4,
            warmup: 100,
            weight_decay: 0.1,
            clip: 1.0,
            log_every: 10,
            eval_every: 200,
            eval_batches: 20,
            sample_prompt: "Amiya:".into(),
            sample_tokens: 60,
            out_dir: PathBuf::from("data/models/run"),
            seed: 1,
            fp16: false,
            resume_state: None,
        }
    }
}

/// Масштаб loss при обучении в fp16 (dynamic loss scaling, Micikevicius и др., 2017).
/// Градиенты меньше ~6e-5 в fp16 теряют точность, а меньше ~6e-8 обнуляются, поэтому
/// обратный проход идёт по loss · scale, а перед шагом оптимизатора градиенты делятся на scale.
/// Если где-то вышла бесконечность — шаг пропускается и масштаб уменьшается вдвое;
/// после `GROW_EVERY` удачных шагов подряд — снова растёт.
pub struct LossScale {
    pub scale: f32,
    good: usize,
    pub skipped: usize,
}

impl LossScale {
    const START: f32 = 1024.0;
    const MAX: f32 = 65536.0;
    const GROW_EVERY: usize = 500;

    pub fn new() -> LossScale {
        LossScale { scale: Self::START, good: 0, skipped: 0 }
    }

    /// Итог шага по сумме квадратов градиентов (уже без масштаба): `true` — шаг делать.
    pub fn update(&mut self, grad_sq: f64) -> bool {
        if !grad_sq.is_finite() {
            self.scale = (self.scale / 2.0).max(1.0);
            self.good = 0;
            self.skipped += 1;
            return false;
        }
        self.good += 1;
        if self.good.is_multiple_of(Self::GROW_EVERY) {
            self.scale = (self.scale * 2.0).min(Self::MAX);
        }
        true
    }
}

impl Default for LossScale {
    fn default() -> Self {
        LossScale::new()
    }
}

/// Средний loss на `n` батчах val. Батчи всегда одни и те же, чтобы оценки были сравнимы между собой.
pub fn evaluate(model: &Model, data: &dyn Batches, batch: usize, n: usize) -> f32 {
    if n == 0 {
        // Нечего считать: пусть оценка не выглядит улучшением (было NaN, из-за чего
        // `val < best` всегда ложно и best.tlm не сохранялся ни разу).
        return f32::INFINITY;
    }
    let mut rng = Rng::new(0xE7A1);
    let mut total = 0.0;
    for _ in 0..n {
        let b = data.sample(batch, &mut rng);
        total += tl_tensor::no_grad(|| model.loss(&b.ids, &b.targets, b.batch).item());
    }
    total / n as f32
}

/// Обучает `model` на месте. Возвращает лучший val loss.
/// `on_eval` вызывается при каждой оценке и может вернуть строки для лога (метрики SFT и т. п.).
pub fn train(
    model: &Model,
    tok: &Tokenizer,
    train_data: &dyn Batches,
    val_data: &dyn Batches,
    cfg: &TrainConfig,
    on_eval: &mut dyn FnMut(&Model) -> String,
) -> Result<f32> {
    fs::create_dir_all(&cfg.out_dir)?;
    let mut log = File::create(cfg.out_dir.join("log.csv"))?;
    writeln!(log, "step,lr,train_loss,val_loss,grad_norm,tokens_per_s")?;

    if cfg.steps == 0 {
        return Err("steps must be at least 1: иначе прогон ничего не делает".into());
    }
    if cfg.accum == 0 {
        return Err("accum must be at least 1: иначе шаги оптимизатора идут по нулевым градиентам".into());
    }
    if cfg.eval_batches == 0 {
        return Err("eval-batches must be at least 1: иначе val loss не считается".into());
    }

    let opt_cfg = AdamWConfig { lr: cfg.lr, weight_decay: cfg.weight_decay, ..AdamWConfig::default() };
    let mut opt = AdamW::new(model.parameters(), opt_cfg);
    let mut rng = Rng::new(cfg.seed);
    let mut sample_rng = Rng::new(cfg.seed ^ 0x5A);
    let eot = tok.special_id("<|endoftext|>").map(|id| id as usize);

    println!(
        "model: {} params | data: {} train / {} val | batch {} × accum {} | {} steps",
        model.num_params(),
        train_data.describe(),
        val_data.describe(),
        cfg.batch,
        cfg.accum,
        cfg.steps
    );

    // fp16 — только если видеокарта его умеет; без него масштаб 1 и шаги не пропускаются
    let mut scaler = (cfg.fp16 && tl_tensor::gpu::set_fp16(true)).then(LossScale::new);
    if cfg.fp16 {
        println!("fp16 matmul: {}", if scaler.is_some() { "on, loss scaling from 1024" } else { "not supported by this GPU" });
    }
    let started = Instant::now();
    let mut window_start = Instant::now();
    let mut window_loss = 0.0f32;
    let mut window_steps = 0usize;
    let mut window_tokens = 0usize;
    let mut best_val = f32::INFINITY;
    let mut start_step = 0usize;

    // Продолжение прерванного прогона: номер шага, счётчик AdamW и моменты восстанавливаются,
    // поэтому расписание lr продолжается, а не начинается предразогретым заново с нуля.
    if let Some(state_path) = &cfg.resume_state {
        let state = crate::resume::load_state(state_path)
            .map_err(|e| format!("{}: {e}", state_path.display()))?;
        opt.set_state(state.adam_t, &state.moments_m, &state.moments_v)
            .map_err(|e| format!("{}: {e}", state_path.display()))?;
        start_step = state.step.min(cfg.steps);
        best_val = state.best_val;
        println!(
            "resumed from {}: step {} of {}, adam t {}, best val loss {:.4}",
            state_path.display(),
            state.step,
            cfg.steps,
            state.adam_t,
            state.best_val
        );
    }

    for step in start_step..cfg.steps {
        let lr = cosine_lr(step, cfg.warmup, cfg.steps, cfg.lr, cfg.min_lr);
        opt.set_lr(lr);
        opt.zero_grad();

        // градиенты нескольких батчей складываются сами: accum_grad их суммирует
        let mut step_loss = 0.0;
        let scale = scaler.as_ref().map_or(1.0, |s| s.scale);
        for _ in 0..cfg.accum {
            let b = train_data.sample(cfg.batch, &mut rng);
            window_tokens += b.ids.len();
            let loss = model.loss(&b.ids, &b.targets, b.batch).mul_scalar(scale / cfg.accum as f32);
            loss.backward();
            step_loss += loss.item() / scale;
        }
        // переполнение в fp16 — шаг оптимизатора пропускается, градиенты обнулятся в начале следующего
        let finite = match scaler.as_mut() {
            Some(s) => {
                for p in opt.params() {
                    p.scale_grad(1.0 / scale);
                }
                s.update(tl_tensor::Tensor::grad_sq_sum_all(opt.params()))
            }
            None => true,
        };
        let grad_norm = if !finite {
            f32::NAN
        } else if cfg.clip > 0.0 {
            clip_grad_norm(opt.params(), cfg.clip)
        } else {
            0.0
        };
        if finite {
            opt.step();
            // Веса изменились: закэшированный идентификатор модели больше их не описывает,
            // иначе префиксный кэш принял бы KV от старых весов за свои.
            model.invalidate_model_id();
        }

        window_loss += step_loss;
        window_steps += 1;
        let done = step + 1;
        let is_last = done == cfg.steps;

        if done % cfg.log_every == 0 || is_last {
            let secs = window_start.elapsed().as_secs_f32();
            let tps = window_tokens as f32 / secs;
            let avg = window_loss / window_steps as f32;
            let eta = started.elapsed().as_secs_f32() / done as f32 * (cfg.steps - done) as f32;
            let fp16 = scaler.as_ref().map_or(String::new(), |s| format!(" | scale {} skipped {}", s.scale, s.skipped));
            println!(
                "step {done:>6}/{} | loss {avg:.4} | lr {lr:.2e} | grad {grad_norm:.2} | {tps:.0} tok/s | ETA {}{fp16}",
                cfg.steps,
                fmt_duration(eta)
            );
            writeln!(log, "{done},{lr},{avg},,{grad_norm},{tps}")?;
            window_start = Instant::now();
            window_loss = 0.0;
            window_steps = 0;
            window_tokens = 0;
        }

        if done % cfg.eval_every == 0 || is_last {
            let t0 = Instant::now();
            let val = evaluate(model, val_data, cfg.batch, cfg.eval_batches);
            model.save(cfg.out_dir.join("last.tlm"))?;
            let improved = val < best_val;
            if improved {
                best_val = val;
                model.save(cfg.out_dir.join("best.tlm"))?;
            }
            let (m, v) = opt.moments();
            save_state(&cfg.out_dir.join("train-state.bin"), done, opt.step_count(), best_val, opt.params(), (m, v))?;
            writeln!(log, "{done},{lr},,{val},,")?;
            log.flush()?;
            println!(
                "──── eval step {done}: val loss {val:.4} (perplexity {:.1}){}",
                val.exp(),
                if improved { ", saved best.tlm" } else { "" }
            );

            if cfg.sample_tokens > 0 {
                let prompt: Vec<usize> = tok.encode(&cfg.sample_prompt).into_iter().map(|t| t as usize).collect();
                let out = generate(model, &prompt, cfg.sample_tokens, &Sampler::default(), eot, &mut sample_rng, |_| {});
                let text: Vec<u32> = prompt.iter().chain(&out).map(|&t| t as u32).collect();
                println!("──── sample: {}", tok.decode(&text).replace('\n', "\n             "));
            }
            let extra = on_eval(model);
            if !extra.is_empty() {
                println!("──── {}", extra.trim_end().replace('\n', "\n     "));
            }
            println!("──── eval took {:.1}s", t0.elapsed().as_secs_f32());
            // время оценки не должно портить подсчёт скорости обучения
            window_start = Instant::now();
        }
    }
    println!("done in {}, best val loss {best_val:.4}", fmt_duration(started.elapsed().as_secs_f32()));
    model.reset_cached_model_id();
    Ok(best_val)
}

fn fmt_duration(secs: f32) -> String {
    let s = secs.max(0.0) as u64;
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

/// Конфигурация для запуска тренировочного цикла GRPO.
#[derive(Clone, Debug)]
pub struct GrpoTrainConfig {
    pub steps: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub clip_grad: f32,
    pub log_every: usize,
    pub eval_every: usize,
    pub out_dir: PathBuf,
    pub seed: u64,
}

impl Default for GrpoTrainConfig {
    fn default() -> Self {
        GrpoTrainConfig {
            steps: 200,
            lr: 1e-5,
            weight_decay: 0.01,
            clip_grad: 1.0,
            log_every: 10,
            eval_every: 50,
            out_dir: PathBuf::from("data/models/grpo_run"),
            seed: 42,
        }
    }
}

/// Цикл обучения с подкреплением по алгоритму GRPO (Group Relative Policy Optimization).
/// Генерирует группы ответов на промпты, оценивает их по правилам/наградам,
/// нормализует преимущества в группе и обновляет веса модели клипированным градиентом политики.
pub fn train_grpo(
    model: &Model,
    ref_model: Option<&Model>,
    tok: &Tokenizer,
    prompts: &[(String, Option<String>)],
    grpo_cfg: &crate::grpo::GrpoConfig,
    train_cfg: &GrpoTrainConfig,
    mut on_log: impl FnMut(usize, f32, f32),
) -> Result<f32> {
    grpo_cfg.validate();
    if prompts.is_empty() {
        return Err("no prompts provided for GRPO training".into());
    }

    fs::create_dir_all(&train_cfg.out_dir)?;
    let mut log = File::create(train_cfg.out_dir.join("grpo_log.csv"))?;
    writeln!(log, "step,loss,avg_reward,avg_advantage")?;

    let mut opt = AdamW::new(
        model.parameters(),
        AdamWConfig {
            lr: train_cfg.lr,
            weight_decay: train_cfg.weight_decay,
            ..AdamWConfig::default()
        },
    );

    let mut rng = Rng::new(train_cfg.seed);
    let mut last_loss = 0.0f32;
    let started = Instant::now();

    for step in 1..=train_cfg.steps {
        // 1. Выбираем случайный промпт (и эталонный ответ при наличии)
        let prompt_idx = rng.gen_range(prompts.len());
        let (prompt_text, target) = &prompts[prompt_idx];

        // 2. Генерируем группу rollouts (G вариантов)
        let rollouts = crate::grpo::generate_group_rollouts(
            model,
            tok,
            prompt_text,
            target.as_deref(),
            grpo_cfg,
            &mut rng,
        );

        let n_rollouts = rollouts.len();
        if n_rollouts == 0 {
            continue;
        }

        let avg_reward: f32 = rollouts.iter().map(|r| r.reward).sum::<f32>() / n_rollouts as f32;
        let avg_adv: f32 = rollouts.iter().map(|r| r.advantage).sum::<f32>() / n_rollouts as f32;

        opt.zero_grad();
        let mut step_loss_val = 0.0f32;

        for rollout in &rollouts {
            // Для вычисления KL дивергенции получаем лог-вероятности опорной модели
            let ref_log_probs = if let Some(ref_m) = ref_model {
                if grpo_cfg.kl_coeff > 0.0 {
                    // Опорная модель только читается: граф ей не нужен и стоил бы памяти.
                    let ref_logits = tl_tensor::no_grad(|| ref_m.forward(&rollout.token_ids, 1));
                    let logits_d = ref_logits.data();
                    let vocab = ref_logits.shape()[1];
                    let mut r_probs = Vec::with_capacity(rollout.token_ids.len().saturating_sub(rollout.prompt_len));
                    for (i, &tok_id) in rollout.token_ids[rollout.prompt_len..].iter().enumerate() {
                        let l_idx = rollout.prompt_len - 1 + i;
                        if l_idx < ref_logits.shape()[0] {
                            let row = &logits_d[l_idx * vocab..(l_idx + 1) * vocab];
                            r_probs.push(crate::grpo::token_log_prob(row, tok_id, grpo_cfg.temperature));
                        }
                    }
                    Some(r_probs)
                } else {
                    None
                }
            } else {
                None
            };

            // Прямой проход текущей модели
            let logits = model.forward(&rollout.token_ids, 1);

            let (loss, _surr) = crate::grpo::grpo_completion_loss(
                &logits,
                rollout,
                grpo_cfg,
                ref_log_probs.as_deref(),
            );

            step_loss_val += loss.item();
            // Накапливаем градиент с нормализацией на размер группы
            let scaled_loss = loss.mul_scalar(1.0 / n_rollouts as f32);
            scaled_loss.backward();
        }

        step_loss_val /= n_rollouts as f32;
        last_loss = step_loss_val;

        if train_cfg.clip_grad > 0.0 {
            clip_grad_norm(&model.parameters(), train_cfg.clip_grad);
        }
        opt.step();

        if step % train_cfg.log_every == 0 || step == train_cfg.steps {
            println!(
                "step {:4}/{}: loss {:.4}, avg reward {:.2}, avg adv {:.2}",
                step, train_cfg.steps, step_loss_val, avg_reward, avg_adv
            );
            writeln!(log, "{step},{step_loss_val},{avg_reward},{avg_adv}")?;
            log.flush()?;
            on_log(step, step_loss_val, avg_reward);
        }

        if step % train_cfg.eval_every == 0 || step == train_cfg.steps {
            let last_path = train_cfg.out_dir.join("grpo_last.tlm");
            model.save(&last_path)?;
        }
    }

    println!("GRPO training finished in {}", fmt_duration(started.elapsed().as_secs_f32()));
    model.reset_cached_model_id();
    Ok(last_loss)
}

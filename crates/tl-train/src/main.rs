//! CLI обучения и генерации.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use tl_model::{Config, Model, QuantizedModel, Session};
use tl_nn::Module;
use tl_tensor::Rng;
use tl_tokenizer::Tokenizer;
use tl_train::{
    eval_qa, generate, load_jsonl, prepare, train, Batches, CopyTask, Mix, Result, Sampler, SftData, TokenData,
    TrainConfig, Windows,
};

const USAGE: &str = "usage:
  tl-train prepare <corpus.txt> <tokenizer.bpe> <data_dir>
  tl-train train --data <data_dir> --tokenizer <tok.bpe> [options]
      --config debug|small|medium|base|large|xl|xxl (debug)  --ctx N  --kv-heads N (GQA)  --qkv-bias true  --init <model.tlm> continue from weights
      --gpu true  train on the GPU (Vulkan): parameters, forward, backward and AdamW live there
      --steps N (2000)  --batch N (16)  --seq N (context of the model)  --accum N (1)
      --lr F (1e-3)  --min-lr F (lr/10)  --warmup N (100)  --wd F (0.1)  --clip F (1.0)
      --log-every N (10)  --eval-every N (200)  --eval-batches N (20)
      --prompt TEXT (\"Amiya:\")  --sample-tokens N (60)  --out DIR (data/models/run)  --seed N (1)
      --copy-head true  add a copy head (pointer) to a new or loaded model
      --copy-rate F (0)  share of batch rows with the copy task (a corpus piece repeated twice)
      --qa-data DIR --qa-rate F (0)  share of rows with QA pairs from DIR/train.jsonl; --eval-qa N (100) on DIR/eval.jsonl
  tl-train sft --init <model.tlm> --tokenizer <tok.bpe> [--data DIR (data/sft)] [--eval-qa N (100)]
      same training options; defaults: --steps 2000 --batch 8 --lr 3e-4 --warmup 50 --eval-every 250
      --pad fixed|longest (fixed on GPU): pad every batch to the longest example of the data, or of the batch
  tl-train orpo --init <model.tlm> --tokenizer <tok.bpe> --data <prefs.jsonl> [--lambda F (0.1)] [--steps N (500)] [--lr F (1e-4)] [--out <out.tlm>]
  tl-train grpo --init <model.tlm> --tokenizer <tok.bpe> [--data <prompts.jsonl>] [--prompt TEXT]
      [--ref <ref.tlm>] [--steps N (100)] [--group-size N (4)] [--temperature F (0.8)]
      [--lr F (1e-5)] [--kl-coeff F (0.04)] [--clip-eps F (0.2)] [--max-tokens N (128)] [--out <out.tlm>]
  tl-train eval-qa <model.tlm> <tokenizer.bpe> <eval.jsonl> [--n N (200)] [--show N (5)] [--gpu true]
  tl-train generate <model.tlm> <tokenizer.bpe> [--prompt TEXT] [--max-tokens N (200)]
      [--temperature F (0.8)] [--top-k N (40)] [--top-p F (0.95)] [--seed N] [--speculative] [--q4]
  tl-train quantize <model.tlm> <out-q8.tlm>   quantize FP32 weights into Q8_0 blocks (~3.5x compression)
  tl-train quantize-q4 <model.tlm> <out-q4.tlm> quantize weights into Q4_0 4-bit blocks (~6.4x compression)
  tl-train quantize-q3 <model.tlm> <out-q3.tlm> quantize weights into Q3_K 3.5-bit blocks (~9.1x compression, <650 MB)
  tl-train quantize-mixed <model.tlm> <out-mixed.tlm> quantize weights into Mixed Q4/Q3_K (~710 MB, lossless)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `--ключ значение` и позиционные аргументы. Неизвестные ключи — ошибка, а не тихое игнорирование.
struct Args {
    positional: Vec<String>,
    flags: HashMap<String, String>,
}

impl Args {
    fn parse(args: Vec<String>) -> Result<Args> {
        let mut positional = Vec::new();
        let mut flags = HashMap::new();
        let mut it = args.into_iter().peekable();
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                Some(key) => {
                    let value = match it.peek() {
                        Some(next) if !next.starts_with("--") => it.next().unwrap(),
                        _ => "true".to_string(),
                    };
                    flags.insert(key.to_string(), value);
                }
                None => positional.push(a),
            }
        }
        Ok(Args { positional, flags })
    }

    fn get<T: FromStr>(&mut self, key: &str, default: T) -> Result<T> {
        match self.flags.remove(key) {
            Some(v) => v.parse().map_err(|_| format!("bad value for --{key}: '{v}'").into()),
            None => Ok(default),
        }
    }

    fn flag(&mut self, key: &str) -> bool {
        self.flags.remove(key).is_some_and(|v| v == "true" || v == "1")
    }

    fn opt(&mut self, key: &str) -> Option<String> {
        self.flags.remove(key)
    }

    fn finish(self) -> Result<()> {
        match self.flags.keys().next() {
            Some(k) => Err(format!("unknown option --{k}\n{USAGE}").into()),
            None => Ok(()),
        }
    }
}

fn run(args: Vec<String>) -> Result<()> {
    let mut a = Args::parse(args)?;
    let pos: Vec<String> = a.positional.clone();
    let pos: Vec<&str> = pos.iter().map(String::as_str).collect();
    match pos.as_slice() {
        ["prepare", corpus, tok_path, out] => {
            a.finish()?;
            let tok = Tokenizer::load(tok_path)?;
            let text = std::fs::read_to_string(corpus).map_err(|e| format!("{corpus}: {e}"))?;
            let (tr, va) = prepare(&text, &tok)?;
            std::fs::create_dir_all(out)?;
            tr.save(PathBuf::from(out).join("train.bin"))?;
            va.save(PathBuf::from(out).join("val.bin"))?;
            println!("train: {} tokens, val: {} tokens -> {out}", tr.len(), va.len());
        }
        ["train"] => {
            let data_dir = PathBuf::from(a.opt("data").ok_or("--data is required")?);
            let tok = Tokenizer::load(a.opt("tokenizer").ok_or("--tokenizer is required")?)?;
            let train_data = TokenData::load(data_dir.join("train.bin"))?;
            let val_data = TokenData::load(data_dir.join("val.bin"))?;
            let model = model_from_args(&mut a, &tok)?;
            let seq = a.get("seq", model.cfg.max_seq_len)?;
            if seq > model.cfg.max_seq_len {
                return Err(format!("--seq {seq} exceeds the model context {}", model.cfg.max_seq_len).into());
            }
            let copy_rate = a.get("copy-rate", 0.0f32)?;
            let qa_rate = a.get("qa-rate", 0.0f32)?;
            let qa_dir = a.opt("qa-data");
            let qa_n = a.get("eval-qa", 100usize)?;
            let cfg = train_config(&mut a, TrainConfig::default())?;
            a.finish()?;
            if copy_rate < 0.0 || qa_rate < 0.0 || copy_rate + qa_rate >= 1.0 {
                return Err("--copy-rate and --qa-rate must be ≥ 0 and sum to less than 1".into());
            }
            if qa_rate > 0.0 && qa_dir.is_none() {
                return Err("--qa-rate needs --qa-data DIR".into());
            }

            // QA-пары из train.jsonl подмешиваются в предобучение (Allen-Zhu, Li 2024),
            // по eval.jsonl после каждой оценки считается точность ответов
            let qa_dir = qa_dir.map(PathBuf::from);
            let qa_train = match &qa_dir {
                Some(d) => Some(SftData::new(&load_jsonl(&d.join("train.jsonl").display().to_string())?, &tok, seq)?),
                None => None,
            };
            let qa_eval = match &qa_dir {
                Some(d) => load_jsonl(&d.join("eval.jsonl").display().to_string())?,
                None => Vec::new(),
            };
            let windows = Windows { data: &train_data, seq_len: seq };
            let copy = CopyTask { data: &train_data, seq_len: seq };
            let mut parts: Vec<(&dyn Batches, f32)> = vec![(&windows, 1.0 - copy_rate - qa_rate)];
            if copy_rate > 0.0 {
                parts.push((&copy, copy_rate));
            }
            if let Some(q) = &qa_train {
                if qa_rate > 0.0 {
                    parts.push((q, qa_rate));
                }
            }
            let pad = tok.special_id("<|endoftext|>").ok_or("tokenizer has no <|endoftext|>")? as usize;
            let tr = Mix { parts, seq_len: seq, pad };
            // val — только корпус, чтобы loss можно было сравнивать с прошлыми запусками
            let va = Windows { data: &val_data, seq_len: seq };
            let mut on_eval = |m: &Model| {
                if qa_eval.is_empty() || qa_n == 0 { String::new() } else { eval_qa(m, &tok, &qa_eval, qa_n, 0).report() }
            };
            train(&model, &tok, &tr, &va, &cfg, &mut on_eval)?;
        }
        ["sft"] => {
            let data_dir = PathBuf::from(a.get("data", "data/sft".to_string())?);
            let tok = Tokenizer::load(a.opt("tokenizer").ok_or("--tokenizer is required")?)?;
            let model = model_from_args(&mut a, &tok)?;
            let train_ex = load_jsonl(&data_dir.join("train.jsonl").display().to_string())?;
            let eval_ex = load_jsonl(&data_dir.join("eval.jsonl").display().to_string())?;
            let mut tr = SftData::new(&train_ex, &tok, model.cfg.max_seq_len)?;
            let mut va = SftData::new(&eval_ex, &tok, model.cfg.max_seq_len)?;
            if tr.skipped + va.skipped > 0 {
                println!("skipped {} train / {} eval examples longer than the context", tr.skipped, va.skipped);
            }
            // fixed — все батчи одной длины (быстрее на видеокарте), longest — до самого длинного в батче
            let on_gpu = model.parameters().first().is_some_and(|p| p.is_gpu());
            let pad = a.get("pad", if on_gpu { "fixed".to_string() } else { "longest".to_string() })?;
            let (mean, p50, p90, max) = tr.length_stats();
            match pad.as_str() {
                "fixed" => {
                    tr = tr.fixed_length(model.cfg.max_seq_len);
                    va = va.fixed_length(model.cfg.max_seq_len);
                }
                "longest" => {}
                other => return Err(format!("--pad {other}: expected fixed or longest").into()),
            }
            println!("example tokens: mean {mean:.0}, median {p50}, p90 {p90}, max {max}; batches padded: {pad}");
            let qa_n = a.get("eval-qa", 100usize)?;
            let defaults = TrainConfig {
                steps: 2000,
                batch: 8,
                lr: 3e-4,
                warmup: 50,
                eval_every: 250,
                sample_tokens: 0,
                out_dir: PathBuf::from("data/models/sft"),
                ..TrainConfig::default()
            };
            let cfg = train_config(&mut a, defaults)?;
            a.finish()?;
            let mut on_eval =
                |m: &Model| if qa_n == 0 { String::new() } else { eval_qa(m, &tok, &eval_ex, qa_n, 0).report() };
            train(&model, &tok, &tr, &va, &cfg, &mut on_eval)?;
        }
        ["orpo"] => {
            let data_file = a.opt("data").ok_or("--data <preferences.jsonl> is required")?;
            let tok = Tokenizer::load(a.opt("tokenizer").ok_or("--tokenizer is required")?)?;
            let model = model_from_args(&mut a, &tok)?;
            let lambda = a.get("lambda", 0.1f32)?;
            let steps = a.get("steps", 500usize)?;
            let lr = a.get("lr", 1e-4f32)?;
            let log_every = a.get("log-every", 10usize)?;
            let out_file = a.opt("out").unwrap_or_else(|| "data/models/orpo.tlm".to_string());
            a.finish()?;

            let examples = tl_train::load_preference_jsonl(&data_file)?;
            let mut dataset = Vec::new();
            for ex in &examples {
                if let Some(item) = tl_train::TokenizedPreference::from_example(ex, &tok, model.cfg.max_seq_len) {
                    dataset.push(item);
                }
            }
            println!("loaded {} valid preference pairs from {}", dataset.len(), data_file);
            if dataset.is_empty() {
                return Err("no valid preference pairs found".into());
            }

            let mut opt = tl_nn::AdamW::new(
                model.parameters(),
                tl_nn::AdamWConfig {
                    lr,
                    weight_decay: 0.01,
                    ..tl_nn::AdamWConfig::default()
                },
            );

            println!("training ORPO for {} steps (lambda={:.2}, lr={:e})...", steps, lambda, lr);
            let mut rng = tl_tensor::Rng::new(42);
            for step in 1..=steps {
                let idx = rng.gen_range(dataset.len());
                let item = &dataset[idx];

                opt.zero_grad();
                let (loss, sft, or) = tl_train::orpo_forward(&model, item, lambda);
                loss.backward();
                tl_nn::clip_grad_norm(&model.parameters(), 1.0);
                opt.step();

                if step % log_every == 0 || step == steps {
                    println!("step {:4}/{}: loss {:.4} (SFT: {:.4}, OR: {:.4})", step, steps, loss.item(), sft, or);
                }
            }
            if let Some(parent) = std::path::Path::new(&out_file).parent() {
                std::fs::create_dir_all(parent)?;
            }
            model.save(&out_file)?;
            println!("saved ORPO aligned model to {}", out_file);
        }
        ["grpo"] => {
            let tok = Tokenizer::load(a.opt("tokenizer").ok_or("--tokenizer is required")?)?;
            let model = model_from_args(&mut a, &tok)?;
            let ref_model = if let Some(ref_path) = a.opt("ref") {
                Some(Model::load(&ref_path)?)
            } else {
                None
            };
            let data_file = a.opt("data");
            let prompt_text = a.opt("prompt");
            let steps = a.get("steps", 100usize)?;
            let lr = a.get("lr", 1e-5f32)?;
            let group_size = a.get("group-size", 4usize)?;
            let temperature = a.get("temperature", 0.8f32)?;
            let clip_eps = a.get("clip-eps", 0.2f32)?;
            let kl_coeff = a.get("kl-coeff", 0.04f32)?;
            let max_new_tokens = a.get("max-tokens", 128usize)?;
            let log_every = a.get("log-every", 5usize)?;
            let eval_every = a.get("eval-every", 25usize)?;
            let out_file = a.opt("out").unwrap_or_else(|| "data/models/grpo.tlm".to_string());
            a.finish()?;

            let prompts = if let Some(path) = data_file {
                tl_train::load_grpo_prompts(path)?
            } else if let Some(p) = prompt_text {
                vec![(p, None)]
            } else {
                vec![
                    ("Explain why the sky is blue. <think>".to_string(), None),
                    ("Solve 2 + 2: <think>".to_string(), Some("4".to_string())),
                ]
            };

            let grpo_cfg = tl_train::GrpoConfig {
                group_size,
                clip_eps,
                kl_coeff,
                temperature,
                max_new_tokens,
            };

            let out_dir = match std::path::Path::new(&out_file).parent() {
                Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                _ => std::path::PathBuf::from("."),
            };

            let train_cfg = tl_train::GrpoTrainConfig {
                steps,
                lr,
                weight_decay: 0.01,
                clip_grad: 1.0,
                log_every,
                eval_every,
                out_dir,
                seed: 42,
            };

            tl_train::train_grpo(
                &model,
                ref_model.as_ref(),
                &tok,
                &prompts,
                &grpo_cfg,
                &train_cfg,
                |_step, _loss, _reward| {},
            )?;

            if let Some(parent) = std::path::Path::new(&out_file).parent() {
                std::fs::create_dir_all(parent)?;
            }
            model.save(&out_file)?;
            println!("saved GRPO model to {}", out_file);
        }
        ["eval-qa", model_path, tok_path, file] => {
            let n = a.get("n", 200usize)?;
            let show = a.get("show", 5usize)?;
            let gpu = a.get("gpu", false)?;
            a.finish()?;
            let model = Model::load(model_path)?;
            if gpu {
                eprintln!("GPU: {}", model.to_gpu()?);
            }
            let tok = Tokenizer::load(tok_path)?;
            let examples = load_jsonl(file)?;
            let m = eval_qa(&model, &tok, &examples, n, show);
            print!("{}", m.report());
            for (q, want, got) in &m.mistakes {
                println!("\nQ: {q}\n   expected: {want}\n   got:      {got}");
            }
        }
        ["generate", model_path, tok_path] => {
            let prompt = a.get("prompt", "Amiya:".to_string())?;
            let max_new = a.get("max-tokens", 200usize)?;
            let d = Sampler::default();
            let sampler = Sampler {
                temperature: a.get("temperature", d.temperature)?,
                top_k: a.get("top-k", d.top_k)?,
                top_p: a.get("top-p", d.top_p)?,
                min_p: a.get("min-p", d.min_p)?,
            };
            let seed = a.get("seed", Rng::new(0).next_u64() ^ now_nanos())?;
            let speculative = a.flag("speculative");
            let quant = a.flag("q4")
                || a.flag("q3")
                || a.flag("mixed")
                || a.flag("quant")
                || model_path.contains("-q4")
                || model_path.contains("q4_0")
                || model_path.contains("-q3")
                || model_path.contains("-mixed");
            let bypass_tau = a.get("bypass-tau", 0.0f32)?;
            a.finish()?;
            let tok = Tokenizer::load(tok_path)?;

            let mut prompt_ids: Vec<usize> = tok.encode(&prompt).into_iter().map(|t| t as usize).collect();
            if prompt_ids.is_empty() {
                // пустой промпт: начинаем «с начала документа»
                prompt_ids.push(tok.special_id("<|endoftext|>").ok_or("no <|endoftext|> token")? as usize);
            } else {
                print!("{prompt}");
            }
            let eot = tok.special_id("<|endoftext|>").map(|id| id as usize);
            let mut out = Utf8Stream::default();
            if quant {
                let mut qmodel = QuantizedModel::load(model_path)?;
                if bypass_tau > 0.0 {
                    qmodel = qmodel.with_bypass_tau(bypass_tau);
                }
                let t0 = std::time::Instant::now();
                if speculative {
                    let mut session = tl_model::QuantizedSession::new(&qmodel);
                    session.feed(&prompt_ids);
                    let (generated, steps) = session.generate_with_lookup_cb(max_new, eot, 3, 5, |id| {
                        out.push(tok.token_bytes(id as u32));
                    });
                    out.flush();
                    println!();
                    let elapsed = t0.elapsed().as_secs_f32();
                    eprintln!(
                        "[Quantized speculative PLD: {} tokens in {} passes in {:.2}s ({:.1} tok/s, {:.2} tok/pass)]",
                        generated.len(),
                        steps,
                        elapsed,
                        generated.len() as f32 / elapsed.max(0.001),
                        generated.len() as f32 / steps.max(1) as f32
                    );
                } else {
                    let generated = qmodel.generate(&prompt_ids, max_new, eot);
                    for &id in &generated {
                        out.push(tok.token_bytes(id as u32));
                    }
                    out.flush();
                    println!();
                    let elapsed = t0.elapsed().as_secs_f32();
                    eprintln!(
                        "[Quantized in-place inference: generated {} tokens in {:.2}s ({:.1} tok/s)]",
                        generated.len(),
                        elapsed,
                        generated.len() as f32 / elapsed.max(0.001)
                    );
                }
            } else if speculative {
                let model = Model::load(model_path)?;
                let mut session = Session::new(&model);
                session.feed(&prompt_ids);
                let (tokens, steps) = session.generate_with_lookup_cb(max_new, eot, 3, 5, |id| {
                    out.push(tok.token_bytes(id as u32));
                });
                out.flush();
                println!();
                eprintln!(
                    "[speculative prompt lookup: generated {} tokens in {} passes ({:.2} tok/pass)]",
                    tokens.len(),
                    steps,
                    tokens.len() as f64 / steps.max(1) as f64
                );
            } else {
                let model = Model::load(model_path)?;
                generate(&model, &prompt_ids, max_new, &sampler, eot, &mut Rng::new(seed), |id| {
                    out.push(tok.token_bytes(id as u32));
                });
                out.flush();
                println!();
            }
        }
        ["quantize", in_path, out_path] => {
            a.finish()?;
            let t0 = std::time::Instant::now();
            println!("loading model from {in_path}...");
            let model = Model::load(in_path)?;
            println!("quantizing weights into Q8_0 blocks and saving to {out_path}...");
            model.save_quantized(out_path)?;
            let orig_size = std::fs::metadata(in_path)?.len();
            let new_size = std::fs::metadata(out_path)?.len();
            println!(
                "done in {:.2}s: {:.1} MB -> {:.1} MB ({:.2}x compression)",
                t0.elapsed().as_secs_f32(),
                orig_size as f64 / (1024.0 * 1024.0),
                new_size as f64 / (1024.0 * 1024.0),
                orig_size as f64 / new_size.max(1) as f64
            );
        }
        ["quantize-q4", in_path, out_path] => {
            a.finish()?;
            let t0 = std::time::Instant::now();
            println!("loading model from {in_path}...");
            let model = Model::load(in_path)?;
            println!("quantizing weights into Q4_0 blocks (4-bit, ~6.4x compression) and saving to {out_path}...");
            model.save_quantized_q4(out_path)?;
            let orig_size = std::fs::metadata(in_path)?.len();
            let new_size = std::fs::metadata(out_path)?.len();
            println!(
                "done in {:.2}s: {:.1} MB -> {:.1} MB ({:.2}x compression)",
                t0.elapsed().as_secs_f32(),
                orig_size as f64 / (1024.0 * 1024.0),
                new_size as f64 / (1024.0 * 1024.0),
                orig_size as f64 / new_size.max(1) as f64
            );
        }
        ["quantize-q3", in_path, out_path] => {
            a.finish()?;
            let t0 = std::time::Instant::now();
            println!("loading model from {in_path}...");
            let model = Model::load(in_path)?;
            println!("quantizing weights into Q3_K super-blocks (3.5-bit, ~9.1x compression) and saving to {out_path}...");
            model.save_quantized_q3(out_path)?;
            let orig_size = std::fs::metadata(in_path)?.len();
            let new_size = std::fs::metadata(out_path)?.len();
            println!(
                "done in {:.2}s: {:.1} MB -> {:.1} MB ({:.2}x compression)",
                t0.elapsed().as_secs_f32(),
                orig_size as f64 / (1024.0 * 1024.0),
                new_size as f64 / (1024.0 * 1024.0),
                orig_size as f64 / new_size.max(1) as f64
            );
        }
        ["quantize-mixed", in_path, out_path] => {
            a.finish()?;
            let t0 = std::time::Instant::now();
            println!("loading model from {in_path}...");
            let model = Model::load(in_path)?;
            println!("quantizing weights into Mixed-Precision (Attention Q4 + FFN Q3_K) and saving to {out_path}...");
            model.save_quantized_mixed(out_path)?;
            let orig_size = std::fs::metadata(in_path)?.len();
            let new_size = std::fs::metadata(out_path)?.len();
            println!(
                "done in {:.2}s: {:.1} MB -> {:.1} MB ({:.2}x compression)",
                t0.elapsed().as_secs_f32(),
                orig_size as f64 / (1024.0 * 1024.0),
                new_size as f64 / (1024.0 * 1024.0),
                orig_size as f64 / new_size.max(1) as f64
            );
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

/// Модель из `--init` или новая по `--config` (debug | small | medium), с `--ctx` вместо стандартного
/// контекста. С `--gpu true` параметры переносятся на видеокарту.
fn model_from_args(a: &mut Args, tok: &Tokenizer) -> Result<Model> {
    let model = match a.opt("init") {
        Some(path) => {
            let mut m = Model::load(&path)?;
            println!(
                "continuing from {path}: только веса. Чтобы продолжить прогон, не теряя \
                 состояние оптимизатора и расписание lr, передай --resume-state <run>/train-state.bin"
            );
            if let Some(ctx) = a.opt("ctx") {
                let ctx_val: usize = ctx.parse().map_err(|_| "bad value for --ctx")?;
                println!("overriding model max_seq_len: {} -> {ctx_val}", m.cfg.max_seq_len);
                m.cfg.max_seq_len = ctx_val;
            }
            if let Some(yarn_scale) = a.opt("yarn") {
                let factor: f32 = yarn_scale.parse().map_err(|_| "bad value for --yarn factor")?;
                let orig_len = m.cfg.max_seq_len;
                println!("applying YaRN RoPE scaling factor {factor} (orig context {orig_len})");
                m.set_rope_scaling(Some(tl_model::RopeScaling::yarn(factor, orig_len)));
                m.cfg.max_seq_len = (orig_len as f32 * factor) as usize;
            }
            m
        }
        None => {
            let config_name = a.get("config", "debug".to_string())?;
            let mut cfg = match Config::from_preset(&config_name, tok.vocab_size()) {
                Some(cfg) => cfg,
                None => return Err(format!("unknown --config '{config_name}' (debug, small, medium, base, large/500m, xl/1b, xxl/1.5b)").into()),
            };
            cfg.max_seq_len = a.get("ctx", cfg.max_seq_len)?;
            if let Some(kv) = a.opt("kv-heads") {
                cfg.n_kv_heads = kv.parse().map_err(|_| "bad value for --kv-heads")?;
            }
            if a.flag("qkv-bias") {
                cfg.qkv_bias = true;
            }
            cfg.validate();
            let seed = a.get("seed", 1u64)?;
            a.flags.insert("seed".into(), seed.to_string()); // нужен и ниже, для батчей
            Model::new(cfg, &mut Rng::new(seed))
        }
    };
    let model = if a.get("copy-head", false)? {
        let had = model.copy.is_some();
        // сид только читаем, не забирая: он нужен и ниже, для батчей
        let seed = a.flags.get("seed").and_then(|v| v.parse().ok()).unwrap_or(1u64);
        let m = model.with_copy_head(&mut Rng::new(seed));
        if !had {
            println!("added a copy head ({} parameters)", tl_model::CopyHead::num_params(&m.cfg));
        }
        m
    } else {
        model
    };
    if model.cfg.vocab_size != tok.vocab_size() {
        return Err("model and tokenizer vocab sizes differ".into());
    }
    if a.get("gpu", false)? {
        println!("training on GPU: {}", model.to_gpu()?);
    }
    Ok(model)
}

/// Общие флаги цикла обучения; `d` — значения по умолчанию для этого режима.
fn train_config(a: &mut Args, d: TrainConfig) -> Result<TrainConfig> {
    let lr = a.get("lr", d.lr)?;
    Ok(TrainConfig {
        steps: a.get("steps", d.steps)?,
        batch: a.get("batch", d.batch)?,
        accum: a.get("accum", d.accum)?,
        lr,
        min_lr: a.get("min-lr", lr / 10.0)?,
        warmup: a.get("warmup", d.warmup)?,
        weight_decay: a.get("wd", d.weight_decay)?,
        clip: a.get("clip", d.clip)?,
        log_every: a.get("log-every", d.log_every)?,
        eval_every: a.get("eval-every", d.eval_every)?,
        eval_batches: a.get("eval-batches", d.eval_batches)?,
        sample_prompt: a.get("prompt", d.sample_prompt)?,
        sample_tokens: a.get("sample-tokens", d.sample_tokens)?,
        out_dir: PathBuf::from(a.get("out", d.out_dir.display().to_string())?),
        seed: a.get("seed", d.seed)?,
        fp16: a.get("fp16", d.fp16)?,
        resume_state: a.opt("resume-state").map(PathBuf::from),
    })
}

fn now_nanos() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

/// Печатает байты токенов по мере появления. Токен может закончиться посреди
/// UTF-8-символа, поэтому неполный хвост придерживаем до следующего токена.
#[derive(Default)]
struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(), // хвост просто ещё не дописан
            Err(_) => self.pending.len(),                         // настоящий мусор: печатаем как есть
        };
        print!("{}", String::from_utf8_lossy(&self.pending[..valid]));
        let _ = std::io::stdout().flush();
        self.pending.drain(..valid);
    }

    fn flush(&mut self) {
        print!("{}", String::from_utf8_lossy(&self.pending));
        self.pending.clear();
    }
}

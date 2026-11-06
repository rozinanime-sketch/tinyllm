//! GRPO (Group Relative Policy Optimization): современный алгоритм обучения с подкреплением
//! из DeepSeek-R1 и DeepSeek-R1-Zero.
//!
//! ### Принцип работы
//! В классическом RLHF (PPO) для оценки ценности состояний требуется отдельная большая
//! модель-критик (Critic / Value Model), удваивающая расход видеопамяти и усложняющая
//! стабилизацию обучения.
//!
//! **GRPO (DeepSeek-R1)** обходится полностью без критика:
//! 1. На один и тот же входной промпт $q$ модель генерирует группу из $G$ вариантов ответов
//!    $\{o_1, o_2, \dots, o_G\}$ с ненулевой температурой.
//! 2. Каждый ответ оценивается правилами/функциями награды (формат `<think>...</think>`,
//!    точность ответа, краткость/длина).
//! 3. Награды нормализуются относительно среднего и дисперсии внутри группы:
//!    $$A_i = \frac{R_i - \text{mean}(R)}{\text{std}(R) + \epsilon}$$
//! 4. Модель обновляется клипированным градиентом политики (PPO-клипинг) с регуляризацией
//!    дивергенции Кульбака-Лейблера (KL) относительно опорной модели.

use tl_model::{Model, Session};
use tl_tensor::{Rng, Tensor};
use tl_tokenizer::Tokenizer;

use crate::sample::Sampler;

/// Конфигурация обучения GRPO.
#[derive(Clone, Debug)]
pub struct GrpoConfig {
    /// Размер группы кандидатов на один промпт (по умолчанию 4).
    pub group_size: usize,
    /// Коэффициент клипирования эпсилон (PPO clip, по умолчанию 0.2).
    pub clip_eps: f32,
    /// Коэффициент штрафа за отклонение от опорной модели (KL penalty beta, по умолчанию 0.04).
    pub kl_coeff: f32,
    /// Температура сэмплинга при генерации вариантов (по умолчанию 0.8).
    pub temperature: f32,
    /// Максимальное количество генерируемых токенов (по умолчанию 128).
    pub max_new_tokens: usize,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        GrpoConfig {
            group_size: 4,
            clip_eps: 0.2,
            kl_coeff: 0.04,
            temperature: 0.8,
            max_new_tokens: 128,
        }
    }
}

impl GrpoConfig {
    /// Проверяет валидность параметров обучения GRPO.
    /// Строго запрещает температуру <= 0 или NaN/Inf: стохастическое исследование политики
    /// и дифференцируемый градиент PPO требуют конечной ненулевой температуры (T > 0).
    pub fn validate(&self) {
        assert!(
            self.temperature.is_finite() && self.temperature > 0.0,
            "GRPO requires finite temperature > 0.0 for stochastic policy exploration, got {}",
            self.temperature
        );
        assert!(self.group_size > 0, "GRPO group_size must be > 0");
        assert!(
            self.clip_eps > 0.0 && self.clip_eps < 1.0,
            "GRPO clip_eps must be in (0, 1), got {}",
            self.clip_eps
        );
        assert!(self.kl_coeff >= 0.0, "GRPO kl_coeff must be non-negative, got {}", self.kl_coeff);
    }
}

/// Вычисляет групповые относительные преимущества (Group Relative Advantages):
/// A_i = (R_i - mean(R)) / (std(R) + eps).
///
/// Если все награды в группе одинаковы (std < eps), возвращает нули (нейтральный сигнал).
pub fn compute_group_advantages(rewards: &[f32], eps: f32) -> Vec<f32> {
    let n = rewards.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = rewards.iter().sum::<f32>() / n as f32;
    let var = rewards.iter().map(|&r| (r - mean).powi(2)).sum::<f32>() / n as f32;
    let std = var.sqrt();
    if std < eps {
        vec![0.0; n]
    } else {
        rewards.iter().map(|&r| (r - mean) / (std + eps)).collect()
    }
}

/// Проверяет формат рассуждений DeepSeek-R1:
/// Наличие тегов `<think>` и `</think>`, непустое рассуждение внутри и наличие финального ответа.
pub fn format_reward(completion: &str) -> f32 {
    let think_start = completion.find("<think>");
    let think_end = completion.find("</think>");

    match (think_start, think_end) {
        (Some(start), Some(end)) if start < end => {
            let reasoning = completion[start + "<think>".len()..end].trim();
            let answer = completion[end + "</think>".len()..].trim();

            if !reasoning.is_empty() && !answer.is_empty() {
                1.0 // Идеальный формат: есть и ход мысли, и итоговый ответ
            } else if !reasoning.is_empty() || !answer.is_empty() {
                0.5 // Частичный формат: есть теги, но одна из частей пуста
            } else {
                0.1 // Только пустые теги
            }
        }
        _ => 0.0, // Теги отсутствуют или нарушен порядок
    }
}

/// Извлекает финальный ответ (отсекая цепочку мыслей `<think>...</think>`, если она есть).
pub fn extract_answer(completion: &str) -> &str {
    if let Some(pos) = completion.rfind("</think>") {
        completion[pos + "</think>".len()..].trim()
    } else {
        completion.trim()
    }
}

/// Нормализует строку для сравнения ответов:
/// приводит к нижнему регистру, обрезает крайнюю пунктуацию и нормализует пробелы.
pub fn normalize_answer(s: &str) -> String {
    let trimmed = s.trim().trim_matches(|c: char| c.is_ascii_punctuation());
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Проверяет, содержится ли `target` в `text` как отдельное изолированное слово или число
/// (с соблюдением границ слов/токенов, исключая ложные совпадения подстрок, напр. "cat" в "scatter" или "4" в "40").
pub fn contains_isolated_word(text: &str, target: &str) -> bool {
    if target.is_empty() {
        return false;
    }
    let text_bytes = text.as_bytes();
    let target_bytes = target.as_bytes();
    let t_len = target_bytes.len();

    if text_bytes.len() < t_len {
        return false;
    }

    for i in 0..=text_bytes.len() - t_len {
        if &text_bytes[i..i + t_len] == target_bytes {
            let left_ok = if i == 0 {
                true
            } else {
                let prev = text_bytes[i - 1];
                !prev.is_ascii_alphanumeric() && prev != b'_'
            };
            let right_ok = if i + t_len == text_bytes.len() {
                true
            } else {
                let next = text_bytes[i + t_len];
                !next.is_ascii_alphanumeric() && next != b'_'
            };
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

/// Проверяет правильность ответа (Accuracy Reward) по эталонному значению (target)
/// с нормализацией регистра/пунктуации и строгой проверкой границ слов/чисел.
pub fn accuracy_reward(completion: &str, target: &str) -> f32 {
    let raw_ans = extract_answer(completion);
    let norm_ans = normalize_answer(raw_ans);
    let norm_tgt = normalize_answer(target);
    if norm_ans.is_empty() || norm_tgt.is_empty() {
        return 0.0;
    }
    if norm_ans == norm_tgt {
        1.0
    } else if contains_isolated_word(&norm_ans, &norm_tgt) {
        0.8
    } else {
        0.0
    }
}

/// Сгенерированный вариант ответа с метаданными для вычисления потерь GRPO.
#[derive(Clone, Debug)]
pub struct GrpoRollout {
    /// Полная последовательность токенов (промпт + сгенерированный ответ).
    pub token_ids: Vec<usize>,
    /// Длина исходного промпта в токенах.
    pub prompt_len: usize,
    /// Текстовое представление сгенерированного ответа.
    pub completion_text: String,
    /// Лог-вероятности каждого сгенерированного токена на момент сэмплинга (pi_old).
    pub old_log_probs: Vec<f32>,
    /// Вычисленная награда за этот ответ.
    pub reward: f32,
    /// Нормализованное относительное преимущество в группе A_i.
    pub advantage: f32,
}

/// Вычисляет логарифм вероятности токена из логитов в соответствии с параметризованной политикой модели:
/// `log_pi(y) = (logits[y] / T) - LSE(logits / T)` с учётом температуры обучения `T`.
///
/// Обеспечивает согласованность распределения вероятностей между этапом сбора ответов (`old_log_probs`)
/// и этапом вычисления градиентов PPO (`log_pi_curr`), гарантируя `ratio = 1.0` на шаге 0.
pub fn token_log_prob(logits: &[f32], token: usize, temperature: f32) -> f32 {
    assert!(
        temperature.is_finite() && temperature > 0.0,
        "token_log_prob requires finite temperature > 0.0, got {temperature}"
    );
    let inv_t = 1.0 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let scaled_max = max_l * inv_t;
    let sum_exp: f32 = logits.iter().map(|&x| (x * inv_t - scaled_max).exp()).sum();
    logits[token] * inv_t - scaled_max - sum_exp.ln()
}

/// Вычисляет функцию потерь GRPO для одного сгенерированного ответа:
/// L = - (1 / |o|) * sum_t [ min(r_t * A, clip(r_t, 1-eps, 1+eps) * A) - beta * D_KL ]
///
/// где r_t = exp(log_pi_theta(y_t) - log_pi_old(y_t)).
pub fn grpo_completion_loss(
    model_logits: &Tensor,
    rollout: &GrpoRollout,
    cfg: &GrpoConfig,
    ref_log_probs: Option<&[f32]>,
) -> (Tensor, f32) {
    cfg.validate();
    let t_total = rollout.token_ids.len();
    let prompt_len = rollout.prompt_len;
    let completion_len = t_total.saturating_sub(prompt_len);

    if completion_len == 0 || prompt_len == 0 {
        return (Tensor::scalar(0.0), 0.0);
    }

    // Дифференцируемое температурное масштабирование логитов:
    // log_pi_theta(y) = (z_y / T) - LSE(z / T) = - CE(z / T, y).
    // Масштабирование через mul_scalar(1/T) гарантирует корректность градиента d(loss)/dz = (1/T) * (softmax(z/T) - 1_y).
    let inv_t = 1.0 / cfg.temperature;
    let scaled_logits = model_logits.mul_scalar(inv_t);

    let vocab_size = model_logits.shape()[1];
    let n_logits = model_logits.shape()[0];
    let logits_data = model_logits.data();

    let mut total_surrogate = 0.0f32;
    let adv = rollout.advantage;
    let inv_len = 1.0 / (completion_len as f32).max(1.0);

    let mut total_loss: Option<Tensor> = None;

    for (step, &token_id) in rollout.token_ids[prompt_len..].iter().enumerate() {
        let logit_idx = prompt_len - 1 + step;
        if logit_idx >= n_logits {
            break;
        }
        let row = &logits_data[logit_idx * vocab_size..(logit_idx + 1) * vocab_size];

        // Лог-вероятность по согласованной с генерацией политике (с учётом температуры)
        let log_pi_curr = token_log_prob(row, token_id, cfg.temperature);

        let log_pi_old = if step < rollout.old_log_probs.len() {
            rollout.old_log_probs[step]
        } else {
            log_pi_curr
        };

        // r_t = pi_theta / pi_old = exp(log_pi_curr - log_pi_old)
        let ratio = (log_pi_curr - log_pi_old).exp();
        let ratio_clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps);

        let surr1 = ratio * adv;
        let surr2 = ratio_clipped * adv;
        let ppo_surr = surr1.min(surr2);

        // KL штраф относительно опорной модели: D_KL ~ exp(log_ref - log_curr) - (log_ref - log_curr) - 1
        let (kl_penalty, kl_grad_weight) = if let Some(ref_lps) = ref_log_probs {
            if step < ref_lps.len() {
                let log_ref = ref_lps[step];
                let diff = log_ref - log_pi_curr;
                (diff.exp() - diff - 1.0, cfg.kl_coeff * (diff.exp() - 1.0))
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        let token_obj = ppo_surr - cfg.kl_coeff * kl_penalty;
        total_surrogate += token_obj;

        // PPO clipping: если surr1 > surr2, градиент суррогата клипирован (равен 0)
        let ppo_weight = if surr1 <= surr2 {
            ratio * adv
        } else {
            0.0
        };

        let token_weight = (ppo_weight + kl_grad_weight) * inv_len;

        if token_weight.abs() > 1e-12 {
            let mut single_target = vec![tl_tensor::IGNORE; n_logits];
            single_target[logit_idx] = token_id;
            let ce_t = scaled_logits.cross_entropy(&single_target);
            let ce_val = -log_pi_curr;
            let ce_diff = ce_t.add_scalar(-ce_val);
            let weighted_ce = ce_diff.mul_scalar(token_weight);
            total_loss = match total_loss {
                Some(acc) => Some(acc + &weighted_ce),
                None => Some(weighted_ce),
            };
        }
    }

    let avg_surrogate = total_surrogate * inv_len;

    let base_loss = match total_loss {
        Some(acc) => acc,
        None => {
            if model_logits.requires_grad() {
                scaled_logits.sum().mul_scalar(0.0)
            } else {
                Tensor::scalar(0.0)
            }
        }
    };

    let loss_tensor = base_loss.add_scalar(-avg_surrogate);
    (loss_tensor, avg_surrogate)
}

/// Генерирует группу вариантов ответов (rollouts) для одного промпта.
pub fn generate_group_rollouts(
    model: &Model,
    tok: &Tokenizer,
    prompt: &str,
    target: Option<&str>,
    cfg: &GrpoConfig,
    rng: &mut Rng,
) -> Vec<GrpoRollout> {
    cfg.validate();
    let eot = tok.special_id("<|endoftext|>").unwrap_or(0) as usize;
    let mut prompt_tokens: Vec<usize> = tok.encode(prompt).into_iter().map(|t| t as usize).collect();
    if prompt_tokens.is_empty() {
        prompt_tokens.push(eot);
    }

    // В GRPO (DeepSeek-R1) сэмплирование вариантов выполняется из чистого температурного распределения политики
    // без усечений top-k/top-p/min-p, чтобы реальное распределение сэмплера строго совпадало с дифференцируемым softmax.
    let sampler = Sampler {
        temperature: cfg.temperature,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };

    let mut rollouts = Vec::with_capacity(cfg.group_size);

    for _ in 0..cfg.group_size {
        let mut tokens = prompt_tokens.clone();
        let mut old_log_probs = Vec::new();
        let mut session = Session::new(model);

        // Прогреваем кэш промптом и получаем логиты первого токена
        let mut logits = session.feed(&tokens);

        // Авторегрессионная генерация ответа
        for _ in 0..cfg.max_new_tokens {
            let next_token = sampler.sample(&logits, rng);

            // Лог-вероятность выбранного действия по параметризованной политике модели (с учётом температуры)
            let log_prob = token_log_prob(&logits, next_token, cfg.temperature);

            old_log_probs.push(log_prob);
            tokens.push(next_token);

            if next_token == eot {
                break;
            }

            logits = session.feed(&[next_token]);
        }

        // Декодируем сгенерированный текст (без промпта)
        let comp_tokens: Vec<u32> = tokens[prompt_tokens.len()..]
            .iter()
            .filter(|&&t| t != eot)
            .map(|&t| t as u32)
            .collect();
        let completion_text = tok.decode(&comp_tokens);

        // Считаем награду: форматирование (<think>...</think>) + правильность
        let r_fmt = format_reward(&completion_text);
        let r_acc = if let Some(tgt) = target {
            accuracy_reward(&completion_text, tgt)
        } else {
            0.0
        };
        let total_reward = r_fmt + 2.0 * r_acc;

        rollouts.push(GrpoRollout {
            token_ids: tokens,
            prompt_len: prompt_tokens.len(),
            completion_text,
            old_log_probs,
            reward: total_reward,
            advantage: 0.0, // Будет заполнено после сбора всей группы
        });
    }

    // Вычисляем групповые относительные преимущества A_i
    let rewards: Vec<f32> = rollouts.iter().map(|r| r.reward).collect();
    let advantages = compute_group_advantages(&rewards, 1e-4);

    for (rollout, adv) in rollouts.iter_mut().zip(advantages) {
        rollout.advantage = adv;
    }

    rollouts
}

/// Загружает примеры промптов для GRPO из текстового или JSONL файла.
/// Поддерживает поля `prompt`/`question` и опциональные `target`/`answer`.
pub fn load_grpo_prompts(path: impl AsRef<std::path::Path>) -> crate::Result<Vec<(String, Option<String>)>> {
    let content = std::fs::read_to_string(path)?;
    let mut prompts = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(line) {
            let prompt = val.get("prompt")
                .or_else(|| val.get("question"))
                .and_then(|v| v.as_str())
                .unwrap_or(line)
                .to_string();
            let target = val.get("target")
                .or_else(|| val.get("answer"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            prompts.push((prompt, target));
        } else {
            prompts.push((line.to_string(), None));
        }
    }
    Ok(prompts)
}

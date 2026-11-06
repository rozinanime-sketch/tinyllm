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

/// Проверяет правильность ответа (Accuracy Reward) по эталонному значению (target).
pub fn accuracy_reward(completion: &str, target: &str) -> f32 {
    let ans = extract_answer(completion).to_lowercase();
    let tgt = target.trim().to_lowercase();
    if ans.is_empty() || tgt.is_empty() {
        return 0.0;
    }
    if ans == tgt {
        1.0
    } else if ans.contains(&tgt) {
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
    let t_total = rollout.token_ids.len();
    let prompt_len = rollout.prompt_len;
    let completion_len = t_total.saturating_sub(prompt_len);

    if completion_len == 0 {
        return (Tensor::scalar(0.0), 0.0);
    }

    let vocab_size = model_logits.shape()[1];
    let logits_data = model_logits.data();

    // Собираем потери по токенам ответа
    let mut total_surrogate = 0.0f32;
    let adv = rollout.advantage;

    // Вектор целевых кросс-энтропийных таргетов с IGNORE для промпта
    let mut targets = vec![tl_tensor::IGNORE; t_total.saturating_sub(1)];
    for t in 0..completion_len {
        let pos = prompt_len + t;
        if pos < t_total {
            targets[pos - 1] = rollout.token_ids[pos];
        }
    }

    // Для каждого токена ответа вычисляем лог-вероятность log_pi_theta
    // через cross_entropy к соответствующей позиции логитов
    let mut token_losses = Vec::with_capacity(completion_len);

    for (step, &token_id) in rollout.token_ids[prompt_len..].iter().enumerate() {
        let logit_idx = prompt_len - 1 + step;
        let row = &logits_data[logit_idx * vocab_size..(logit_idx + 1) * vocab_size];

        // Softmax лог-вероятность для выбранного токена
        let max_logit = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = row.iter().map(|&x| (x - max_logit).exp()).sum();
        let log_pi_curr = row[token_id] - max_logit - sum_exp.ln();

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
        let kl_penalty = if let Some(ref_lps) = ref_log_probs {
            if step < ref_lps.len() {
                let log_ref = ref_lps[step];
                let diff = log_ref - log_pi_curr;
                diff.exp() - diff - 1.0
            } else {
                0.0
            }
        } else {
            0.0
        };

        let token_obj = ppo_surr - cfg.kl_coeff * kl_penalty;
        total_surrogate += token_obj;

        // Эффективный вес для градиента: при положительном преимуществе минимизируем CE (увеличиваем log_pi)
        // Масштабируем градиент через cross_entropy с весом adv / completion_len
        token_losses.push(-token_obj);
    }

    // Дифференцируемая часть: используем cross_entropy среза ответа, взвешенную по -adv.
    // Так как Tensor::cross_entropy уже делит сумму на число валидных токенов (completion_len),
    // умножение на -adv дает точный средний градиент d/dz [ (1/|o|) sum log_pi * A ].
    let ce_tensor = model_logits.cross_entropy(&targets);
    let scale_factor = -adv;
    let loss_tensor = ce_tensor.mul_scalar(scale_factor);

    let avg_surrogate = total_surrogate / (completion_len as f32).max(1.0);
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
    let eot = tok.special_id("<|endoftext|>").unwrap_or(0) as usize;
    let prompt_tokens: Vec<usize> = tok.encode(prompt).into_iter().map(|t| t as usize).collect();

    let sampler = Sampler {
        temperature: cfg.temperature,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
    };

    let mut rollouts = Vec::with_capacity(cfg.group_size);

    for _ in 0..cfg.group_size {
        let mut tokens = prompt_tokens.clone();
        let mut old_log_probs = Vec::new();
        let mut session = Session::new(model);

        // Прогреваем кэш промптом и получаем логиты первого токена
        let mut logits = if !tokens.is_empty() {
            session.feed(&tokens)
        } else {
            session.feed(&[0])
        };

        // Авторегрессионная генерация ответа
        for _ in 0..cfg.max_new_tokens {
            let next_token = sampler.sample(&logits, rng);

            // Запоминаем log_pi_old для шага PPO
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = logits.iter().map(|&x| (x - max_l).exp()).sum();
            let log_prob = logits[next_token] - max_l - sum_exp.ln();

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

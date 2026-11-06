//! DPO (Direct Preference Optimization, Rafailov et al., 2023).
//!
//! Напрямую оптимизирует языковую модель по человеческим предпочтениям
//! без явного обучения отдельной reward-модели и без нестабильности классического RL (PPO).
//!
//! Функция потерь DPO:
//!
//! $$L_{DPO}(\pi_\theta; \pi_{ref}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right]$$
//!
//! где $\pi_\theta$ — обучаемая модель, $\pi_{ref}$ — замороженная опорная модель (reference),
//! а $\beta$ — коэффициент регуляризации KL-дивергенции.

use tl_model::Model;
use tl_tensor::{Tensor, IGNORE};

use crate::orpo::TokenizedPreference;

/// Конфигурация прямого обучения по предпочтениям (DPO).
#[derive(Clone, Debug, PartialEq)]
pub struct DpoConfig {
    /// Коэффициент температуры $\beta$ (обычно от 0.05 до 0.5; по умолчанию 0.1).
    pub beta: f32,
    /// Сглаживание меток (label smoothing, от 0.0 до 0.2).
    pub label_smoothing: f32,
    /// Использовать ли нормализацию по числу токенов ответа.
    pub length_normalization: bool,
}

impl Default for DpoConfig {
    fn default() -> Self {
        DpoConfig {
            beta: 0.1,
            label_smoothing: 0.0,
            length_normalization: false,
        }
    }
}

/// Выходные метрики шага DPO.
#[derive(Clone, Debug)]
pub struct DpoOutput {
    /// Тензор потерь с графом автодифференцирования.
    pub loss: Tensor,
    /// Неявная награда для предпочтительного ответа $R(x, y_w)$.
    pub chosen_reward: f32,
    /// Неявная награда для отвергнутого ответа $R(x, y_l)$.
    pub rejected_reward: f32,
    /// Разница наград (Margin) $R(x, y_w) - R(x, y_l)$.
    pub margin: f32,
    /// Точность классификации предпочтения (1.0 если margin > 0, иначе 0.0).
    pub accuracy: f32,
}

/// Вычисляет суммарную логарифмическую вероятность ответа для заданной последовательности.
pub fn sequence_log_prob(
    model: &Model,
    ids: &[usize],
    targets: &[usize],
    length_normalized: bool,
) -> (Tensor, f32) {
    let v = model.cfg.vocab_size;
    let logits = model.forward(ids, 1);
    let n_active = targets.iter().filter(|&&t| t != IGNORE).count().max(1);

    // cross_entropy возвращает среднюю CE = -1/N * sum(log p)
    let ce = logits.reshape(&[ids.len(), v]).cross_entropy(targets);

    let (log_prob_tensor, scalar) = if length_normalized {
        let lp = ce.mul_scalar(-1.0);
        let s = -ce.item();
        (lp, s)
    } else {
        let lp = ce.mul_scalar(-(n_active as f32));
        let s = -ce.item() * (n_active as f32);
        (lp, s)
    };

    (log_prob_tensor, scalar)
}

/// Вычисляет логарифмическую вероятность на замороженной модели (без построения графа autograd).
pub fn ref_sequence_log_prob(
    ref_model: &Model,
    ids: &[usize],
    targets: &[usize],
    length_normalized: bool,
) -> f32 {
    tl_tensor::no_grad(|| {
        let (_, scalar) = sequence_log_prob(ref_model, ids, targets, length_normalized);
        scalar
    })
}

/// Вычисляет функцию потерь DPO по тензорам логарифмических вероятностей.
pub fn dpo_loss(
    pi_logp_w: &Tensor,
    pi_logp_l: &Tensor,
    ref_logp_w: f32,
    ref_logp_l: f32,
    config: &DpoConfig,
) -> DpoOutput {
    assert!(config.beta > 0.0 && config.beta.is_finite(), "DPO beta must be positive and finite");
    let beta = config.beta;

    // log_ratio = log(pi / ref) = log pi - log ref
    let log_ratio_w = pi_logp_w.add_scalar(-ref_logp_w);
    let log_ratio_l = pi_logp_l.add_scalar(-ref_logp_l);

    // Delta log-ratio: (log pi_w - log ref_w) - (log pi_l - log ref_l)
    let diff = &log_ratio_w - &log_ratio_l;
    let margin_tensor = diff.mul_scalar(beta);

    // Мягкое ограничение диапазона для численной стабильности
    let capped_margin = margin_tensor.soft_cap(30.0);

    // -log sigmoid(margin) = ln(1 + exp(-margin))
    let neg_margin = capped_margin.mul_scalar(-1.0);
    let main_loss = neg_margin.exp().add_scalar(1.0).log();

    let loss = if config.label_smoothing > 0.0 {
        // -log sigmoid(-margin) = ln(1 + exp(margin))
        let alt_loss = capped_margin.exp().add_scalar(1.0).log();
        let eps = config.label_smoothing;
        &main_loss.mul_scalar(1.0 - eps) + &alt_loss.mul_scalar(eps)
    } else {
        main_loss
    };

    let chosen_reward = beta * (pi_logp_w.item() - ref_logp_w);
    let rejected_reward = beta * (pi_logp_l.item() - ref_logp_l);
    let margin = chosen_reward - rejected_reward;
    let accuracy = if margin > 0.0 { 1.0 } else { 0.0 };

    DpoOutput {
        loss,
        chosen_reward,
        rejected_reward,
        margin,
        accuracy,
    }
}

/// Выполняет один прямой проход DPO для пары chosen / rejected ответов.
pub fn dpo_forward(
    policy_model: &Model,
    ref_model: &Model,
    item: &TokenizedPreference,
    config: &DpoConfig,
) -> DpoOutput {
    assert!(
        !item.chosen_ids.is_empty() && !item.rejected_ids.is_empty(),
        "chosen and rejected sequences must not be empty"
    );
    let (pi_logp_w, _) = sequence_log_prob(
        policy_model,
        &item.chosen_ids,
        &item.chosen_targets,
        config.length_normalization,
    );
    let (pi_logp_l, _) = sequence_log_prob(
        policy_model,
        &item.rejected_ids,
        &item.rejected_targets,
        config.length_normalization,
    );

    let ref_logp_w = ref_sequence_log_prob(
        ref_model,
        &item.chosen_ids,
        &item.chosen_targets,
        config.length_normalization,
    );
    let ref_logp_l = ref_sequence_log_prob(
        ref_model,
        &item.rejected_ids,
        &item.rejected_targets,
        config.length_normalization,
    );

    dpo_loss(&pi_logp_w, &pi_logp_l, ref_logp_w, ref_logp_l, config)
}

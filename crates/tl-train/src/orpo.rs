//! ORPO (Odds Ratio Preference Optimization): совереное выравнивание моделей
//! без опорной модели (reference model) и без лишнего расхода памяти.
//!
//! В отличие от DPO, требующего держать в памяти две полные модели (активную политику
//! и замороженную reference-модель), ORPO объединяет SFT и preference alignment
//! в единую монолитную функцию потерь:
//!
//! ```text
//! L_ORPO = L_SFT(chosen) + lambda * L_OR(chosen, rejected)
//! ```
//!
//! где L_OR = -log sigmoid(log odds(chosen) - log odds(rejected)).

use tl_model::Model;
use tl_tensor::{Tensor, IGNORE};
use tl_tokenizer::Tokenizer;

use crate::Result;

/// Пример предпочтений (prompt + chosen ответ + rejected ответ).
#[derive(Clone, Debug, PartialEq)]
pub struct PreferenceExample {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
}

/// Токенизированный пример предпочтений, готовый для прогона через модель.
#[derive(Clone, Debug)]
pub struct TokenizedPreference {
    pub chosen_ids: Vec<usize>,
    pub chosen_targets: Vec<usize>,
    pub rejected_ids: Vec<usize>,
    pub rejected_targets: Vec<usize>,
}

impl TokenizedPreference {
    /// Токенизирует пример предпочтений с маскированием промпта (IGNORE на токенах промпта).
    pub fn from_example(ex: &PreferenceExample, tok: &Tokenizer, max_len: usize) -> Option<Self> {
        let eot = tok.special_id("<|endoftext|>")? as usize;
        let prompt: Vec<usize> = tok.encode(&ex.prompt).into_iter().map(|t| t as usize).collect();
        let chosen: Vec<usize> = tok.encode(&ex.chosen).into_iter().map(|t| t as usize).collect();
        let rejected: Vec<usize> = tok.encode(&ex.rejected).into_iter().map(|t| t as usize).collect();

        let full_w: Vec<usize> = prompt.iter().chain(&chosen).copied().chain([eot]).collect();
        let full_l: Vec<usize> = prompt.iter().chain(&rejected).copied().chain([eot]).collect();

        if full_w.len() - 1 > max_len || full_l.len() - 1 > max_len {
            return None;
        }

        let chosen_ids = full_w[..full_w.len() - 1].to_vec();
        let chosen_targets = (1..full_w.len())
            .map(|j| if j < prompt.len() { IGNORE } else { full_w[j] })
            .collect();

        let rejected_ids = full_l[..full_l.len() - 1].to_vec();
        let rejected_targets = (1..full_l.len())
            .map(|j| if j < prompt.len() { IGNORE } else { full_l[j] })
            .collect();

        Some(TokenizedPreference {
            chosen_ids,
            chosen_targets,
            rejected_ids,
            rejected_targets,
        })
    }
}

/// Загружает датасет предпочтений из JSONL: `{"prompt": "...", "chosen": "...", "rejected": "..."}`.
pub fn load_preference_jsonl(path: &str) -> Result<Vec<PreferenceExample>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
        let s = |k: &str| v[k].as_str().map(String::from).ok_or_else(|| format!("{path}:{}: no '{k}'", i + 1));
        out.push(PreferenceExample {
            prompt: s("prompt")?,
            chosen: s("chosen")?,
            rejected: s("rejected")?,
        });
    }
    Ok(out)
}

/// Вычисляет log-odds по средней кросс-энтропии последовательности:
/// log(odds) = log(p / (1 - p)) = log(p) - log(1 - p) = -ce - log(1 - exp(-ce)).
pub fn log_odds(loss_ce: &Tensor) -> Tensor {
    // log_p = -ce
    let log_p = loss_ce.mul_scalar(-1.0);
    let p = log_p.exp();
    // 1 - p = 1.0 - p; отсекаем отрицательные значения и прибавляем eps для стабильности log
    let one_minus_p = p.mul_scalar(-1.0).add_scalar(1.0).relu().add_scalar(1e-7);
    let log_one_minus_p = one_minus_p.log();
    &log_p - &log_one_minus_p
}

/// Вычисляет общую функцию потерь ORPO:
/// L_total = L_sft(chosen) + lambda * L_or(chosen, rejected).
///
/// Возвращает (total_loss_tensor, sft_scalar, or_scalar).
pub fn orpo_loss(ce_chosen: &Tensor, ce_rejected: &Tensor, lambda: f32) -> (Tensor, f32, f32) {
    let log_odds_w = log_odds(ce_chosen);
    let log_odds_l = log_odds(ce_rejected);
    let log_ratio = &log_odds_w - &log_odds_l;

    // Для предотвращения переполнения exp(-ratio) при сильном расхождении используем мягкое ограничение [-20, 20]
    let capped_ratio = log_ratio.soft_cap(20.0);
    let neg_ratio = capped_ratio.mul_scalar(-1.0);
    // L_or = ln(1 + exp(-ratio))
    let or_loss = neg_ratio.exp().add_scalar(1.0).log();

    let total = ce_chosen + &or_loss.mul_scalar(lambda);
    let sft_val = ce_chosen.item();
    let or_val = or_loss.item();
    (total, sft_val, or_val)
}

/// Прямой проход ORPO по модели: вычисляет логиты chosen и rejected, потери и строительный граф autograd.
pub fn orpo_forward(
    model: &Model,
    item: &TokenizedPreference,
    lambda: f32,
) -> (Tensor, f32, f32) {
    let v = model.cfg.vocab_size;
    let logits_w = model.forward(&item.chosen_ids, 1);
    let ce_w = logits_w.reshape(&[item.chosen_ids.len(), v]).cross_entropy(&item.chosen_targets);

    let logits_l = model.forward(&item.rejected_ids, 1);
    let ce_l = logits_l.reshape(&[item.rejected_ids.len(), v]).cross_entropy(&item.rejected_targets);

    orpo_loss(&ce_w, &ce_l, lambda)
}

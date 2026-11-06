//! Спекулятивное декодирование с отдельной draft-моделью (Leviathan et al., 2023; Chen et al., 2023).
//!
//! Быстрая компактная черновая модель (draft model) генерирует `k` токенов-кандидатов подряд,
//! а основная целевая модель (target model) проверяет весь черновик за один параллельный шаг.
//!
//! В жадном режиме результат математически строго эквивалентен последовательной генерации target-моделью.

use crate::{greedy_no_repeat, Session};

/// Статистика спекулятивного декодирования.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    /// Общее число сгенерированных токенов.
    pub total_tokens: usize,
    /// Число прямых проходов (шагов) целевой модели.
    pub target_steps: usize,
    /// Число предложенных драфт-токенов.
    pub draft_tokens: usize,
    /// Число принятых драфт-токенов целевой моделью.
    pub accepted_tokens: usize,
}

impl SpeculativeStats {
    /// Доля принятых драфт-токенов целевой моделью (0.0 .. 1.0).
    pub fn acceptance_rate(&self) -> f32 {
        if self.draft_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f32 / self.draft_tokens as f32
        }
    }
}

/// Выполняет спекулятивную генерацию токенов с использованием целевой и черновой моделей.
///
/// Входные сессии `target` и `draft` должны быть предварительно инициализированы
/// одним и тем же исходным промптом.
pub fn generate_speculative(
    target: &mut Session<'_>,
    draft: &mut Session<'_>,
    max_new: usize,
    stop: Option<usize>,
    k: usize,
) -> (Vec<usize>, SpeculativeStats) {
    generate_speculative_cb(target, draft, max_new, stop, k, |_| {})
}

/// Выполняет спекулятивную генерацию токенов с обратным вызовом `on_token` для каждого подтверждённого токена.
pub fn generate_speculative_cb(
    target: &mut Session<'_>,
    draft: &mut Session<'_>,
    max_new: usize,
    stop: Option<usize>,
    k: usize,
    mut on_token: impl FnMut(usize),
) -> (Vec<usize>, SpeculativeStats) {
    let mut out = Vec::new();
    let mut stats = SpeculativeStats::default();
    let k = k.max(1);

    if target.tokens().is_empty() || max_new == 0 {
        return (out, stats);
    }

    // 1. Получаем начальные логиты целевой модели
    let mut cur_logits = if let Some(logits) = target.last_logits.take() {
        logits
    } else if target.cache.is_empty() {
        stats.target_steps += 1;
        let ids = target.tokens().to_vec();
        target.tokens.clear();
        target.feed(&ids)
    } else {
        let last_tok = *target.tokens().last().unwrap();
        let len = target.tokens().len();
        target.rollback(len - 1);
        stats.target_steps += 1;
        target.feed(&[last_tok])
    };

    while out.len() < max_new {
        // Шаг 1: Жадный выбор следующего подтверждённого токена из логитов целевой модели
        let next_tok = greedy_no_repeat(&cur_logits, &out);
        if Some(next_tok) == stop {
            break;
        }

        out.push(next_tok);
        on_token(next_tok);
        stats.total_tokens += 1;

        if out.len() >= max_new {
            target.feed(&[next_tok]);
            draft.feed(&[next_tok]);
            stats.target_steps += 1;
            break;
        }

        // Синхронизируем черновую модель с подтверждённым токеном
        let mut draft_logits = draft.feed(&[next_tok]);

        // Проверяем возможность спекулятивного шага
        let draft_budget = k.min(max_new - out.len());
        let can_speculate = draft_budget > 0
            && target.cache.len() + draft_budget + 1 < target.model.cfg.max_seq_len
            && draft.cache.len() + draft_budget < draft.model.cfg.max_seq_len;

        if !can_speculate {
            // Обычный шаг целевой модели без спекуляции
            cur_logits = target.feed(&[next_tok]);
            stats.target_steps += 1;
            continue;
        }

        // Шаг 2: Черновая модель генерирует цепочку из k кандидатов
        let draft_start_tokens = draft.tokens().len();
        let mut candidate_drafts = Vec::with_capacity(draft_budget);

        for _ in 0..draft_budget {
            let d_tok = greedy_no_repeat(&draft_logits, &out);
            if Some(d_tok) == stop {
                break;
            }
            candidate_drafts.push(d_tok);
            if out.len() + candidate_drafts.len() >= max_new {
                break;
            }
            draft_logits = draft.feed(&[d_tok]);
        }

        if candidate_drafts.is_empty() {
            cur_logits = target.feed(&[next_tok]);
            stats.target_steps += 1;
            continue;
        }

        let num_drafted = candidate_drafts.len();
        stats.draft_tokens += num_drafted;

        // Шаг 3: Целевая модель параллельно проверяет все токены черновика
        // candidate содержит [next_tok, draft_0, draft_1, ...]
        let mut candidate = Vec::with_capacity(1 + num_drafted);
        candidate.push(next_tok);
        candidate.extend_from_slice(&candidate_drafts);

        let target_start_len = target.tokens().len();
        target.tokens.extend_from_slice(&candidate);
        let (h_data, start_pos) = target.model.forward_cached_hidden(&candidate, &mut target.cache);
        stats.target_steps += 1;
        let d = target.model.cfg.d_model;

        let mut accepted = 0;
        let mut rejected_at = None;

        for i in 0..num_drafted {
            let hv = &h_data[i * d..(i + 1) * d];
            let logits_i = target.model.logits_for_h(hv, &target.cache, start_pos + i);
            let predicted = greedy_no_repeat(&logits_i, &out);

            if Some(predicted) == stop {
                target.rollback(target_start_len + 1 + accepted);
                draft.rollback(draft_start_tokens);
                return (out, stats);
            }

            if predicted == candidate_drafts[i] {
                // Драфт-токен подтверждён!
                out.push(predicted);
                on_token(predicted);
                stats.total_tokens += 1;
                stats.accepted_tokens += 1;
                accepted += 1;
            } else {
                // Драфт-токен отклонён целевой моделью. Заменяем его на истинный predicted
                out.push(predicted);
                on_token(predicted);
                stats.total_tokens += 1;
                rejected_at = Some((i, predicted));
                break;
            }
        }

        if let Some((_idx, corrected_tok)) = rejected_at {
            // Откатываем целевую сессию до принятых токенов + исправленного
            target.rollback(target_start_len + 1 + accepted);
            // Синхронизируем черновую модель: откатываем неподтверждённые драфты и скармливаем исправленный
            draft.rollback(draft_start_tokens);
            draft.feed(&[corrected_tok]);

            if out.len() < max_new {
                stats.target_steps += 1;
                cur_logits = target.feed(&[corrected_tok]);
            }
        } else {
            // Все драфт-токены подтверждены!
            // Берём бонусный логит после последнего подтверждённого драфта
            let last_idx = num_drafted;
            let hv_last = &h_data[last_idx * d..(last_idx + 1) * d];
            cur_logits = target.model.logits_for_h(hv_last, &target.cache, start_pos + last_idx);

            // Черновая сессия уже имеет в контексте все подтверждённые токены
        }
    }

    (out, stats)
}

//! Выбор следующего токена и генерация текста.

use tl_model::{Model, Session};
use tl_tensor::Rng;

/// Как выбирать следующий токен из логитов.
#[derive(Clone, Debug)]
pub struct Sampler {
    /// 0 — всегда самый вероятный токен; 1 — как предсказала модель;
    /// меньше 1 — осторожнее, больше 1 — смелее и бессвязнее.
    pub temperature: f32,
    /// Выбирать только из k самых вероятных токенов (0 — без ограничения).
    pub top_k: usize,
    /// Выбирать из минимального набора токенов с суммарной вероятностью ≥ p (1.0 — без ограничения).
    pub top_p: f32,
    /// Min-P (адаптивный порог от максимальной вероятности): отсекать токены с p < p_max * min_p (0.0 — без ограничения).
    pub min_p: f32,
}

impl Default for Sampler {
    fn default() -> Self {
        Sampler { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05 }
    }
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0 }
    }

    /// Вероятности токенов после temperature, top-k, top-p и min-p (отсечённые = 0).
    pub fn probabilities(&self, logits: &[f32]) -> Vec<f32> {
        let n = logits.len();
        let mut probs = vec![0.0f32; n];
        if self.temperature <= 0.0 {
            let best = (0..n).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).expect("empty logits");
            probs[best] = 1.0;
            return probs;
        }

        // кандидаты по убыванию логита: O(N) QuickSelect вместо O(N log N) сортировки всех 8192 элементов
        let mut order: Vec<usize> = (0..n).collect();
        if self.top_k > 0 && self.top_k < n {
            order.select_nth_unstable_by(self.top_k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
            order.truncate(self.top_k);
            order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        } else {
            order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        }

        let max = logits[order[0]];
        let exps: Vec<f32> = order.iter().map(|&i| ((logits[i] - max) / self.temperature).exp()).collect();
        let sum: f32 = exps.iter().sum();

        // top-p: идём от самого вероятного, пока не наберём нужную массу
        let mut keep = order.len();
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            for (j, e) in exps.iter().enumerate() {
                acc += e / sum;
                if acc >= self.top_p {
                    keep = j + 1;
                    break;
                }
            }
        }

        // min-p: отсекаем токены с p < p_max * min_p
        if self.min_p > 0.0 && !exps.is_empty() {
            let p_max = exps[0] / sum;
            let p_threshold = p_max * self.min_p;
            let mut min_p_keep = 1;
            for (j, e) in exps[..keep].iter().enumerate() {
                if e / sum >= p_threshold {
                    min_p_keep = j + 1;
                } else {
                    break;
                }
            }
            keep = min_p_keep;
        }

        let kept_sum: f32 = exps[..keep].iter().sum();
        for (j, &i) in order[..keep].iter().enumerate() {
            probs[i] = exps[j] / kept_sum;
        }
        probs
    }

    pub fn sample(&self, logits: &[f32], rng: &mut Rng) -> usize {
        let probs = self.probabilities(logits);
        let r = rng.next_f32();
        let mut acc = 0.0;
        let mut last = 0;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                acc += p;
                last = i;
                if r < acc {
                    return i;
                }
            }
        }
        last // из-за округления сумма может чуть не дотянуть до 1
    }
}

/// Продолжает `prompt` максимум на `max_new` токенов. Останавливается на `stop`, если он задан.
/// `on_token` вызывается для каждого нового токена (удобно печатать текст по мере появления).
pub fn generate(
    model: &Model,
    prompt: &[usize],
    max_new: usize,
    sampler: &Sampler,
    stop: Option<usize>,
    rng: &mut Rng,
    mut on_token: impl FnMut(usize),
) -> Vec<usize> {
    // KV-кэш: каждый новый токен — один короткий проход, а не пересчёт всего контекста
    let mut session = Session::new(model);
    let mut logits = session.feed(prompt);
    let mut out = Vec::new();
    for i in 0..max_new {
        let next = sampler.sample(&logits, rng);
        if Some(next) == stop {
            break;
        }
        out.push(next);
        on_token(next);
        if i + 1 < max_new {
            logits = session.feed(&[next]);
        }
    }
    out
}

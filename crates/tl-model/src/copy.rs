//! Копирующая голова (pointer sentinel: Merity и др., 2016, «Pointer Sentinel Mixture Models»;
//! та же идея, что pointer-generator у See и др., 2017).
//!
//! Обычный выход модели выбирает токен из словаря. Копирующая голова вместо этого
//! смотрит на токены контекста и может взять любой из них как есть:
//!
//! ```text
//! h = RMSNorm(x)                                 [B, T, D]
//! α = causal_softmax(q(h) · k(h)ᵀ / √Dc)         [B, T, T]  куда смотреть (только назад)
//! p_copy[t, ids[j]] += α[t, j]                   [B, T, V]  вес позиции j достаётся токену ids[j]
//! g = sigmoid(gate(h))                           [B, T, 1]  доля «словаря»
//! p = g · softmax(h · Eᵀ) + (1 − g) · p_copy
//! ```
//!
//! Модель возвращает `log p` вместо логитов: softmax(log p) = p, поэтому loss,
//! сэмплер и всё остальное работают без изменений.
//!
//! Зачем: маленькая модель с трудом учит копирование «сама» и подставляет запомненные
//! имена вместо имени из источника. Здесь копирование — одна операция внимания,
//! которой надо лишь научиться указывать на нужную позицию.

use tl_nn::{Linear, Module};
use tl_tensor::{Rng, Tensor};

use crate::{Config, INIT_STD};

/// Начальное смещение затвора: sigmoid(2) ≈ 0.88 — сначала модель почти целиком
/// полагается на словарь и ведёт себя как без головы.
const GATE_BIAS: f32 = 2.0;
/// Защита от log(0).
pub(crate) const EPS: f32 = 1e-9;

#[derive(Clone, Debug)]
pub struct CopyHead {
    pub wq: Linear,
    pub wk: Linear,
    pub gate: Linear,
    pub(crate) dim: usize,
}

impl CopyHead {
    pub fn new(cfg: &Config, rng: &mut Rng) -> CopyHead {
        let (d, dc) = (cfg.d_model, cfg.head_dim());
        let gate = Linear::with_init(d, 1, true, INIT_STD, rng);
        if let Some(b) = &gate.bias {
            b.set_data(vec![GATE_BIAS]);
        }
        CopyHead {
            wq: Linear::with_init(d, dc, false, INIT_STD, rng),
            wk: Linear::with_init(d, dc, false, INIT_STD, rng),
            gate,
            dim: dc,
        }
    }

    pub fn num_params(cfg: &Config) -> usize {
        2 * cfg.d_model * cfg.head_dim() + cfg.d_model + 1
    }

    pub fn to_gpu(&self) {
        self.wq.weight.to_gpu();
        if let Some(b) = &self.wq.bias { b.to_gpu(); }
        self.wk.weight.to_gpu();
        if let Some(b) = &self.wk.bias { b.to_gpu(); }
        self.gate.weight.to_gpu();
        if let Some(b) = &self.gate.bias { b.to_gpu(); }
    }

    pub fn to_cpu(&self) {
        self.wq.weight.move_to_cpu();
        if let Some(b) = &self.wq.bias { b.move_to_cpu(); }
        self.wk.weight.move_to_cpu();
        if let Some(b) = &self.wk.bias { b.move_to_cpu(); }
        self.gate.weight.move_to_cpu();
        if let Some(b) = &self.gate.bias { b.move_to_cpu(); }
    }

    /// `h` [B, T, D] после финальной нормы, `logits` [B, T, V] словаря, `ids` — входные токены,
    /// Позиция t смотрит на позиции 0..=t. Результат — log p [B, T, V].
    pub fn forward(&self, h: &Tensor, logits: &Tensor, ids: &[usize]) -> Tensor {
        let v = logits.shape()[2];
        let scores = self.wq.forward(h).matmul(&self.wk.forward(h).transpose());
        let p_copy = scores.causal_softmax(self.scale()).scatter_cols(ids, v);
        logits.pointer_mix(&self.gate.forward(h), &p_copy, EPS)
    }

    /// То же для одной (последней) позиции при генерации: `h_last` [D], ключи и токены всего
    /// контекста из кэша (последний — сам текущий токен). Без графа вычислений.
    pub(crate) fn last(&self, h_last: &Tensor, logits: &[f32], cache: &CopyCache) -> Vec<f32> {
        let pos = cache.ids.len().saturating_sub(1);
        self.at_pos(h_last, logits, cache, pos)
    }

    /// Считает копирование для позиции контекста `pos`: смотрит только на позиции 0..=pos.
    pub(crate) fn at_pos(&self, h: &Tensor, logits: &[f32], cache: &CopyCache, pos: usize) -> Vec<f32> {
        let q = self.wq.forward(h).to_vec();
        let dc = self.dim;
        let valid_len = (pos + 1).min(cache.ids.len());
        let valid_k = &cache.k[..valid_len * dc];
        let mut scores: Vec<f32> =
            valid_k.chunks(dc).map(|k| k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() * self.scale()).collect();
        softmax_in_place(&mut scores);
        let mut probs = logits.to_vec();
        softmax_in_place(&mut probs);
        let g = 1.0 / (1.0 + (-self.gate.forward(h).to_vec()[0]).exp());
        for p in probs.iter_mut() {
            *p *= g;
        }
        for (&id, a) in cache.ids[..valid_len].iter().zip(&scores) {
            probs[id] += (1.0 - g) * a;
        }
        probs.into_iter().map(|p| (p + EPS).ln()).collect()
    }

    /// Дописывает в кэш ключи новых позиций (`h` [1, t, D]) и их токены.
    pub(crate) fn append(&self, h: &Tensor, ids: &[usize], cache: &mut CopyCache) {
        cache.k.extend(self.wk.forward(h).data().iter());
        cache.ids.extend_from_slice(ids);
    }

    pub(crate) fn scale(&self) -> f32 {
        1.0 / (self.dim as f32).sqrt()
    }

    pub(crate) fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut ps = vec![("copy.wq".to_string(), self.wq.weight.clone()), ("copy.wk".to_string(), self.wk.weight.clone())];
        ps.push(("copy.gate.weight".to_string(), self.gate.weight.clone()));
        ps.extend(self.gate.bias.clone().map(|b| ("copy.gate.bias".to_string(), b)));
        ps
    }
}

impl Module for CopyHead {
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|(_, t)| t).collect()
    }
}

/// Ключи копирующей головы и токены всех позиций, уже прошедших через модель.
#[derive(Clone, Debug, Default)]
pub struct CopyCache {
    k: Vec<f32>,
    ids: Vec<usize>,
}

impl CopyCache {
    pub fn truncate(&mut self, new_len: usize, dim: usize) {
        if new_len < self.ids.len() {
            self.ids.truncate(new_len);
            if dim > 0 {
                self.k.truncate(new_len * dim);
            }
        }
    }

    /// Удаляет ровно `count` токенов и соответствующих векторов ключей начиная с позиции `start`.
    pub fn evict_range(&mut self, start: usize, count: usize, dim: usize) {
        if count == 0 || start >= self.ids.len() {
            return;
        }
        let end = (start + count).min(self.ids.len());
        self.ids.drain(start..end);

        if dim > 0 {
            let start_k = start * dim;
            let end_k = end * dim;
            if start_k < self.k.len() {
                let actual_end_k = end_k.min(self.k.len());
                self.k.drain(start_k..actual_end_k);
            }
        }
    }

    /// Применяет политику StreamingLLM (Attention Sinks) к кэшу копирующей головы:
    /// сохраняет первые `sink_tokens` (якоря) и скользящее окно последних `window_tokens`,
    /// удаляя вытесненные токены и их векторы ключей.
    pub fn evict_streaming(&mut self, sink_tokens: usize, window_tokens: usize, dim: usize) {
        let evict_count = self.ids.len().saturating_sub(sink_tokens + window_tokens);
        self.evict_range(sink_tokens, evict_count, dim);
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn ids(&self) -> &[usize] {
        &self.ids
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

fn softmax_in_place(xs: &mut [f32]) {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in xs.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in xs.iter_mut() {
        *x /= sum;
    }
}

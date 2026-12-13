//! tl-model: мини-Llama — декодер-трансформер в духе современных открытых моделей.
//!
//! ```text
//! ids [B, T]
//!   → tok_emb                                   [B, T, D]
//!   → N × Block:
//!        x = x + Attention(RMSNorm(x))          causal, RoPE на q и k
//!        x = x + SwiGLU(RMSNorm(x))
//!   → RMSNorm → x · tok_embᵀ                    [B, T, V]  (веса эмбеддингов общие с выходом)
//!   [→ копирующая голова, если copy_head]       log p [B, T, V]  (см. copy.rs)
//! ```
//!
//! Смещений (bias) нет нигде, позиции кодируются только через RoPE.

mod batch;
mod checkpoint;
mod copy;
pub mod lookup;
pub mod paged;
pub mod prefix;
pub mod quantized_cache;
pub mod quantized;
pub mod grammar;
pub mod mla;
pub mod speculative;
pub mod continuous;

use tl_nn::{Embedding, Linear, Module, RMSNorm, Rope, SwiGLU};
use tl_tensor::{Rng, Tensor};

pub use checkpoint::CheckpointError;
pub use batch::{greedy_no_repeat, LOOP_MAX_PERIOD};
pub use continuous::{ContinuousBatchEngine, FinishReason, PagedForwardModel, SamplingParams, SequencePhase, StepOutput};
pub use copy::CopyHead;
pub use mla::{MlaAttention, MlaCache, MlaConfig};
pub use grammar::{JsonGrammar, FsmState, NumState, Utf8Cont};
pub use lookup::PromptLookup;
pub use paged::{paged_attention_decode_step, BlockPool, PagedBlock, PagedKvCache, PagedLayerCache, PagedSession, DEFAULT_BLOCK_SIZE};
pub use prefix::PrefixKvCache;
pub use quantized_cache::{QuantizedKvCache, QuantizedLayerCache};
pub use quantized::{AnyQuantizedMatrix, QuantizedBlockQ4, QuantizedLinear, QuantizedModel, QuantizedSession};
pub use speculative::{generate_speculative, generate_speculative_cb, SpeculativeStats};
pub use tl_nn::RopeScaling;
use copy::CopyCache;

const INIT_STD: f32 = 0.02;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    /// Размер вектора токена (D).
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// Число голов ключей и значений (Grouped-Query Attention, GQA).
    /// Если равно `n_heads`, модель использует стандартное Multi-Head Attention (MHA).
    pub n_kv_heads: usize,
    /// Скрытый размер SwiGLU.
    pub d_ff: usize,
    /// Максимальная длина контекста в токенах.
    pub max_seq_len: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
    /// Копирующая голова поверх выхода (см. [`CopyHead`]).
    pub copy_head: bool,
    /// Смещения (bias) в проекциях внимания Q, K, V (как в Qwen 2.5).
    pub qkv_bias: bool,
    /// Мягкое ограничение логитов внимания: cap * tanh(scores / cap) (как в Gemma 2).
    pub attn_logit_soft_cap: Option<f32>,
    /// Мягкое ограничение финальных логитов модели: cap * tanh(logits / cap).
    pub final_logit_soft_cap: Option<f32>,
    /// Масштабирование позиций RoPE для расширения контекста (Linear или YaRN).
    pub rope_scaling: Option<RopeScaling>,
}

impl Config {
    /// ~0.5M параметров при словаре 1024: для отладки, учится за минуты.
    pub fn debug(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 4,
            d_ff: 352,
            max_seq_len: 64,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// ~4.3M параметров при словаре 4096: основная модель для CPU.
    pub fn small(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 256,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 4,
            // ≈ 8/3 · D, округлено до кратного 32: столько же параметров, сколько у обычного MLP 4D
            d_ff: 704,
            max_seq_len: 256,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// ~27M параметров при словаре 4096: для обучения на видеокарте (`--gpu true`).
    pub fn medium(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 8,
            d_ff: 1376, // ≈ 8/3 · D, кратно 32
            max_seq_len: 512,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// ~88M параметров при словаре 4096 (~91M при 8192): для облачной видеокарты (Kaggle T4).
    /// Глубже и шире medium; голова — те же 64 числа.
    pub fn base(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: 12,
            d_ff: 2048, // ≈ 8/3 · D, кратно 32
            max_seq_len: 512,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// ~486M параметров при словаре 8192: для мощных GPU (уровень SmolLM-360M / Qwen-0.5B).
    pub fn large(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 1280,
            n_layers: 24,
            n_heads: 16,
            n_kv_heads: 16,
            d_ff: 3456, // ≈ 8/3 · D, кратно 32
            max_seq_len: 512,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// ~1.03B параметров при словаре 8192: полноразмерный собеседник (уровень LLaMA-1B / Qwen-1B).
    /// Контекст 1024 токена для ведения развёрнутого диалога.
    pub fn xl(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 2048,
            n_layers: 20,
            n_heads: 16,
            n_kv_heads: 16,
            d_ff: 5504, // ≈ 8/3 · D, кратно 32
            max_seq_len: 1024,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// ~1.53B параметров при словаре 8192: флагманский собеседник (уровень Qwen 2.5 1.5B).
    /// Контекст 2048 токенов, GQA 8:1 (16:2) и нативный FlashAttention causal. Идеально для RTX 5090 (32GB) и RTX PRO 6000 (96GB) в Molab.
    pub fn xxl(vocab_size: usize) -> Config {
        Config {
            vocab_size,
            d_model: 2048,
            n_layers: 28,
            n_heads: 16,
            n_kv_heads: 2,
            d_ff: 7168, // кратно 32
            max_seq_len: 2048,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: false,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    }

    /// Ищет встроенный пресет конфигурации по имени (`debug`, `small`, `medium`, `base`, `large`, `xl`, `xxl`).
    pub fn from_preset(name: &str, vocab_size: usize) -> Option<Config> {
        match name.trim().to_ascii_lowercase().as_str() {
            "debug" => Some(Config::debug(vocab_size)),
            "small" => Some(Config::small(vocab_size)),
            "medium" => Some(Config::medium(vocab_size)),
            "base" => Some(Config::base(vocab_size)),
            "large" | "500m" => Some(Config::large(vocab_size)),
            "xl" | "1b" => Some(Config::xl(vocab_size)),
            "xxl" | "1.5b" => Some(Config::xxl(vocab_size)),
            _ => None,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Фактическое число KV-голов с учётом fallback:
    /// если `n_kv_heads == 0` или `n_kv_heads > n_heads`, используется стандартное MHA (`n_heads`).
    pub fn actual_n_kv_heads(&self) -> usize {
        if self.n_kv_heads == 0 || self.n_kv_heads > self.n_heads {
            self.n_heads
        } else {
            self.n_kv_heads
        }
    }

    /// Число параметров модели с этим конфигом (без её создания).
    pub fn num_params(&self) -> usize {
        let (v, d, f) = (self.vocab_size, self.d_model, self.d_ff);
        let dh = self.head_dim();
        let n_kv = self.actual_n_kv_heads();
        let kv_dim = n_kv * dh;
        let attn_weights = d * d + 2 * d * kv_dim + d * d;
        let bias_weights = if self.qkv_bias { d + 2 * kv_dim } else { 0 };
        let per_block = attn_weights + bias_weights + 3 * d * f + 2 * d;
        let copy = if self.copy_head { CopyHead::num_params(self) } else { 0 };
        v * d + self.n_layers * per_block + d + copy
    }

    pub fn validate(&self) {
        assert!(self.vocab_size > 0 && self.n_layers > 0, "empty model config: {self:?}");
        let n_kv = self.actual_n_kv_heads();
        assert!(
            self.d_model.is_multiple_of(self.n_heads),
            "d_model {} is not divisible by n_heads {}",
            self.d_model,
            self.n_heads
        );
        assert!(
            self.n_heads.is_multiple_of(n_kv),
            "n_heads {} is not divisible by n_kv_heads {}",
            self.n_heads,
            n_kv
        );
        assert!(self.head_dim().is_multiple_of(2), "head_dim must be even for RoPE");
    }
}

// ---------------------------------------------------------------------------
// внимание
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Attention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    attn_logit_soft_cap: Option<f32>,
}

impl Attention {
    fn new(cfg: &Config, out_std: f32, rng: &mut Rng) -> Attention {
        let d = cfg.d_model;
        let dh = cfg.head_dim();
        let n_kv = cfg.actual_n_kv_heads();
        let kv_dim = n_kv * dh;
        let lin = |in_dim: usize, out_dim: usize, bias: bool, std: f32, rng: &mut Rng| {
            Linear::with_init(in_dim, out_dim, bias, std, rng)
        };
        Attention {
            wq: lin(d, d, cfg.qkv_bias, INIT_STD, rng),
            wk: lin(d, kv_dim, cfg.qkv_bias, INIT_STD, rng),
            wv: lin(d, kv_dim, cfg.qkv_bias, INIT_STD, rng),
            wo: lin(d, d, false, out_std, rng),
            n_heads: cfg.n_heads,
            n_kv_heads: n_kv,
            attn_logit_soft_cap: cfg.attn_logit_soft_cap,
        }
    }

    /// x [B, T, D] -> [B, T, D], токен i видит токены 0..=i.
    fn forward(&self, x: &Tensor, rope: &Rope) -> Tensor {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (h, dh) = (self.n_heads, d / self.n_heads);
        let h_kv = self.n_kv_heads;
        let q = rope.apply_heads(&self.wq.forward(x).reshape(&[b, t, h, dh]));
        let k_raw = rope.apply_heads(&self.wk.forward(x).reshape(&[b, t, h_kv, dh]));
        let v_raw = self.wv.forward(x).reshape(&[b, t, h_kv, dh]).permute(&[0, 2, 1, 3]);

        let scale = 1.0 / (dh as f32).sqrt();
        let out = match self.attn_logit_soft_cap {
            Some(cap) if cap > 0.0 => {
                let (k, v) = if h_kv == h {
                    (k_raw, v_raw)
                } else {
                    let groups = h / h_kv;
                    (k_raw.repeat_kv(groups), v_raw.repeat_kv(groups))
                };
                let scores = q.matmul(&k.transpose()).mul_scalar(scale).soft_cap(cap);
                scores.causal_softmax(1.0).matmul(&v)
            }
            _ => q.flash_attn_causal(&k_raw, &v_raw, scale),
        };
        let merged = out.permute(&[0, 2, 1, 3]).reshape(&[b, t, d]);
        self.wo.forward(&merged)
    }

    /// То же для генерации: x [1, t, D] — только новые токены. Их ключи и значения
    /// дописываются в `cache`, а запросы смотрят на все ключи кэша.
    fn forward_cached(&self, x: &Tensor, rope: &Rope, cache: &mut LayerCache) -> Tensor {
        let (t, d) = (x.shape()[1], x.shape()[2]);
        let (h, dh) = (self.n_heads, d / self.n_heads);
        let h_kv = self.n_kv_heads;
        let pos = cache.absolute_position;
        let q = rope.apply(&self.wq.forward(x).reshape(&[1, t, h, dh]).permute(&[0, 2, 1, 3]), pos);
        let k = rope.apply(&self.wk.forward(x).reshape(&[1, t, h_kv, dh]).permute(&[0, 2, 1, 3]), pos);
        let v = self.wv.forward(x).reshape(&[1, t, h_kv, dh]).permute(&[0, 2, 1, 3]);
        let cache_start = cache.len;
        cache.append(&k.data(), &v.data(), t);
        let (keys_kv, values_kv) = cache.tensors();
        let total = cache.len;

        let (keys, values) = if h_kv == h {
            (keys_kv, values_kv)
        } else {
            let groups = h / h_kv;
            (keys_kv.repeat_kv(groups), values_kv.repeat_kv(groups))
        };

        // новый токен i стоит на позиции cache_start + i и видит ключи 0..=cache_start + i
        let mask: Vec<f32> = (0..t * total)
            .map(|idx| if idx % total > cache_start + idx / total { f32::NEG_INFINITY } else { 0.0 })
            .collect();
        let mask = Tensor::from_vec(mask, &[t, total]);
        let scale = 1.0 / (dh as f32).sqrt();
        // Мягкое ограничение применяется ДО маски, как в обучающем пути (cap, затем причинная
        // softmax). Иначе tanh(−inf) = −1 превращал закрытые позиции в −cap, и при t > 1
        // будущие токены получали вес exp(−cap) вместо нуля.
        let scores = q.matmul(&keys.transpose()).mul_scalar(scale);
        let scores = match self.attn_logit_soft_cap {
            Some(cap) if cap > 0.0 => scores.soft_cap(cap),
            _ => scores,
        };
        let out = (&scores + &mask).softmax().matmul(&values);
        self.wo.forward(&out.permute(&[0, 2, 1, 3]).reshape(&[1, t, d]))
    }

    fn forward_paged(
        &self,
        x: &Tensor,
        rope: &Rope,
        layer_cache: &mut PagedLayerCache,
        pool: &mut BlockPool,
    ) -> Tensor {
        let (t, d) = (x.shape()[1], x.shape()[2]);
        assert_eq!(t, 1, "PagedAttention forward_paged supports single-token decode steps");
        let (h, dh) = (self.n_heads, d / self.n_heads);
        let h_kv = self.n_kv_heads;
        let pos = layer_cache.absolute_position;

        let mut q_vec = self.wq.forward(x).to_vec();
        let mut k_vec = self.wk.forward(x).to_vec();
        let v_vec = self.wv.forward(x).to_vec();

        rope.apply_to_slice(&mut q_vec, pos, h);
        rope.apply_to_slice(&mut k_vec, pos, h_kv);

        layer_cache.append_token(pool, &k_vec, &v_vec);

        let mut attn_out = vec![0.0f32; d];
        paged_attention_decode_step(
            &q_vec,
            layer_cache,
            pool,
            h,
            h_kv,
            dh,
            self.attn_logit_soft_cap,
            &mut attn_out,
        );

        let out_t = Tensor::from_vec(attn_out, &[1, 1, d]);
        self.wo.forward(&out_t)
    }
}

// ---------------------------------------------------------------------------
// KV-кэш
// ---------------------------------------------------------------------------

/// Ключи и значения одного слоя для уже обработанных токенов, отдельно по головам.
#[derive(Clone, Debug)]
pub struct LayerCache {
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) k: Vec<Vec<f32>>,
    pub(crate) v: Vec<Vec<f32>>,
    pub(crate) len: usize,
    pub absolute_position: usize,
}

impl LayerCache {
    /// `k`, `v` — данные формы [1, H, t, Dh].
    pub(crate) fn append(&mut self, k: &[f32], v: &[f32], t: usize) {
        let block = t * self.head_dim;
        for h in 0..self.heads {
            self.k[h].extend_from_slice(&k[h * block..(h + 1) * block]);
            self.v[h].extend_from_slice(&v[h * block..(h + 1) * block]);
        }
        self.len += t;
        self.absolute_position += t;
    }

    /// Весь кэш как тензоры [1, H, len, Dh].
    fn tensors(&self) -> (Tensor, Tensor) {
        let shape = [1, self.heads, self.len, self.head_dim];
        (Tensor::from_vec(self.k.concat(), &shape), Tensor::from_vec(self.v.concat(), &shape))
    }

    /// Откатывает кэш слоя до `new_len` токенов с сохранением монотонности абсолютной позиции RoPE.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            let diff = self.len - new_len;
            for h in 0..self.heads {
                self.k[h].truncate(new_len * self.head_dim);
                self.v[h].truncate(new_len * self.head_dim);
            }
            self.len = new_len;
            self.absolute_position = self.absolute_position.saturating_sub(diff);
        }
    }

    /// Применяет политику StreamingLLM (Attention Sinks):
    /// Сохраняет первые `sink_tokens` (якоря внимания) и скользящее окно последних `window_tokens`,
    /// гарантируя фиксированный расход памяти O(1) бесконечно 24/7.
    pub fn evict_streaming(&mut self, sink_tokens: usize, window_tokens: usize) {
        if self.len <= sink_tokens + window_tokens {
            return;
        }
        let evict_count = self.len - sink_tokens - window_tokens;
        let hd = self.head_dim;
        for h in 0..self.heads {
            let start = sink_tokens * hd;
            let end = start + evict_count * hd;
            self.k[h].drain(start..end);
            self.v[h].drain(start..end);
        }
        self.len -= evict_count;
    }
}

/// KV-кэш всей модели: генерация нового токена не пересчитывает весь контекст.
#[derive(Clone, Debug)]
pub struct KvCache {
    pub(crate) layers: Vec<LayerCache>,
    copy: CopyCache,
}

impl KvCache {
    pub fn new(cfg: &Config) -> KvCache {
        let n_kv = cfg.actual_n_kv_heads();
        let layer = || LayerCache {
            heads: n_kv,
            head_dim: cfg.head_dim(),
            k: vec![Vec::new(); n_kv],
            v: vec![Vec::new(); n_kv],
            len: 0,
            absolute_position: 0,
        };
        KvCache { layers: (0..cfg.n_layers).map(|_| layer()).collect(), copy: CopyCache::default() }
    }

    /// Откатывает весь кэш модели до `new_len` токенов.
    pub fn truncate(&mut self, new_len: usize, copy_dim: usize) {
        for l in &mut self.layers {
            l.truncate(new_len);
        }
        let dc = if copy_dim > 0 {
            copy_dim
        } else {
            self.layers.first().map_or(0, |l| l.head_dim)
        };
        self.copy.truncate(new_len, dc);
    }

    /// Применяет политику StreamingLLM (Attention Sinks) ко всем слоям модели и к CopyCache.
    pub fn evict_streaming(&mut self, sink_tokens: usize, window_tokens: usize) {
        for l in &mut self.layers {
            l.evict_streaming(sink_tokens, window_tokens);
        }
        let copy_dim = self.layers.first().map_or(0, |l| l.head_dim);
        self.copy.evict_streaming(sink_tokens, window_tokens, copy_dim);
    }

    /// Ссылка на кэш копирующей головы.
    pub fn copy_cache(&self) -> &CopyCache {
        &self.copy
    }

    /// Сколько токенов уже в кэше.
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len)
    }

    pub fn absolute_position(&self) -> usize {
        self.layers.first().map_or(0, |l| l.absolute_position)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Module for Attention {
    fn parameters(&self) -> Vec<Tensor> {
        [&self.wq, &self.wk, &self.wv, &self.wo].iter().flat_map(|l| l.parameters()).collect()
    }
}

/// Маска [T, T]: 0 на и под диагональю, -inf выше (токен не видит будущие токены).
pub fn causal_mask(t: usize) -> Tensor {
    let data = (0..t * t)
        .map(|i| if i % t > i / t { f32::NEG_INFINITY } else { 0.0 })
        .collect();
    Tensor::from_vec(data, &[t, t])
}

// ---------------------------------------------------------------------------
// блок и модель
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Block {
    pub attn_norm: RMSNorm,
    pub attn: Attention,
    pub ffn_norm: RMSNorm,
    pub ffn: SwiGLU,
}

impl Block {
    fn forward(&self, x: &Tensor, rope: &Rope) -> Tensor {
        let x = x + &self.attn.forward(&self.attn_norm.forward(x), rope);
        &x + &self.ffn.forward(&self.ffn_norm.forward(&x))
    }

    fn forward_cached(&self, x: &Tensor, rope: &Rope, cache: &mut LayerCache) -> Tensor {
        let x = x + &self.attn.forward_cached(&self.attn_norm.forward(x), rope, cache);
        &x + &self.ffn.forward(&self.ffn_norm.forward(&x))
    }

    fn forward_paged(
        &self,
        x: &Tensor,
        rope: &Rope,
        layer_cache: &mut PagedLayerCache,
        pool: &mut BlockPool,
    ) -> Tensor {
        let x = x + &self.attn.forward_paged(&self.attn_norm.forward(x), rope, layer_cache, pool);
        &x + &self.ffn.forward(&self.ffn_norm.forward(&x))
    }

    pub fn to_gpu(&self) {
        self.attn_norm.gamma.to_gpu();
        self.attn.wq.weight.to_gpu();
        self.attn.wk.weight.to_gpu();
        self.attn.wv.weight.to_gpu();
        self.attn.wo.weight.to_gpu();
        if let Some(b) = &self.attn.wq.bias { b.to_gpu(); }
        if let Some(b) = &self.attn.wk.bias { b.to_gpu(); }
        if let Some(b) = &self.attn.wv.bias { b.to_gpu(); }
        self.ffn_norm.gamma.to_gpu();
        self.ffn.w1.weight.to_gpu();
        self.ffn.w3.weight.to_gpu();
        self.ffn.w2.weight.to_gpu();
    }

    pub fn to_cpu(&self) {
        self.attn_norm.gamma.move_to_cpu();
        self.attn.wq.weight.move_to_cpu();
        self.attn.wk.weight.move_to_cpu();
        self.attn.wv.weight.move_to_cpu();
        self.attn.wo.weight.move_to_cpu();
        if let Some(b) = &self.attn.wq.bias { b.move_to_cpu(); }
        if let Some(b) = &self.attn.wk.bias { b.move_to_cpu(); }
        if let Some(b) = &self.attn.wv.bias { b.move_to_cpu(); }
        self.ffn_norm.gamma.move_to_cpu();
        self.ffn.w1.weight.move_to_cpu();
        self.ffn.w3.weight.move_to_cpu();
        self.ffn.w2.weight.move_to_cpu();
    }

    pub fn is_gpu(&self) -> bool {
        self.attn.wq.weight.is_gpu()
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        let p = |name: &str, t: &Tensor| (format!("{prefix}.{name}"), t.clone());
        let mut list = vec![
            p("attn_norm.gamma", &self.attn_norm.gamma),
            p("attn.wq", &self.attn.wq.weight),
            p("attn.wk", &self.attn.wk.weight),
            p("attn.wv", &self.attn.wv.weight),
            p("attn.wo", &self.attn.wo.weight),
            p("ffn_norm.gamma", &self.ffn_norm.gamma),
            p("ffn.w1", &self.ffn.w1.weight),
            p("ffn.w3", &self.ffn.w3.weight),
            p("ffn.w2", &self.ffn.w2.weight),
        ];
        if let Some(b) = &self.attn.wq.bias { list.push(p("attn.bq", b)); }
        if let Some(b) = &self.attn.wk.bias { list.push(p("attn.bk", b)); }
        if let Some(b) = &self.attn.wv.bias { list.push(p("attn.bv", b)); }
        list
    }
}

#[derive(Debug)]
pub(crate) struct CachedModelId(std::sync::atomic::AtomicU64);

impl CachedModelId {
    pub const fn new() -> Self {
        Self(std::sync::atomic::AtomicU64::new(0))
    }

    #[inline]
    pub fn get(&self) -> Option<u64> {
        let v = self.0.load(std::sync::atomic::Ordering::Acquire);
        if v == 0 {
            None
        } else {
            Some(v)
        }
    }

    #[inline]
    pub fn set(&self, val: u64) {
        let v = if val == 0 { 1 } else { val };
        self.0.store(v, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    pub fn clear(&self) {
        self.0.store(0, std::sync::atomic::Ordering::Release);
    }
}

impl Clone for CachedModelId {
    fn clone(&self) -> Self {
        Self(std::sync::atomic::AtomicU64::new(self.0.load(std::sync::atomic::Ordering::Relaxed)))
    }
}

impl Default for CachedModelId {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub cfg: Config,
    pub tok_emb: Embedding,
    pub blocks: Vec<Block>,
    pub norm: RMSNorm,
    pub copy: Option<CopyHead>,
    /// Зафиксированный идентификатор весов (после загрузки чекпоинта). `Cell`, чтобы
    /// обучение могло сбрасывать его через `&Model`: веса меняются на каждом шаге.
    pub precomputed_model_id: std::cell::Cell<Option<u64>>,
    cached_model_id: CachedModelId,
    rope: Rope,
}

impl Model {
    pub fn new(mut cfg: Config, rng: &mut Rng) -> Model {
        cfg.n_kv_heads = cfg.actual_n_kv_heads();
        cfg.validate();
        // выходные проекции блоков пишут в общий residual-поток; уменьшаем их разброс,
        // чтобы сумма вкладов 2·N слоёв не разрасталась (как в GPT-2)
        let out_std = INIT_STD / (2.0 * cfg.n_layers as f32).sqrt();
        let blocks = (0..cfg.n_layers)
            .map(|_| Block {
                attn_norm: RMSNorm::new(cfg.d_model, cfg.norm_eps),
                attn: Attention::new(&cfg, out_std, rng),
                ffn_norm: RMSNorm::new(cfg.d_model, cfg.norm_eps),
                ffn: SwiGLU::new(cfg.d_model, cfg.d_ff, out_std, rng),
            })
            .collect();
        let tok_emb = Embedding::new(cfg.vocab_size, cfg.d_model, rng);
        // голова создаётся последней: веса остальных частей при том же сиде не меняются
        let copy = cfg.copy_head.then(|| CopyHead::new(&cfg, rng));
        let rope = Rope::with_optional_scaling(cfg.head_dim(), cfg.rope_base, cfg.rope_scaling);
        Model {
            tok_emb,
            blocks,
            norm: RMSNorm::new(cfg.d_model, cfg.norm_eps),
            copy,
            precomputed_model_id: std::cell::Cell::new(None),
            cached_model_id: CachedModelId::new(),
            rope,
            cfg,
        }
    }

    /// Устанавливает динамическое масштабирование контекста RoPE (Linear или YaRN).
    pub fn set_rope_scaling(&mut self, scaling: Option<RopeScaling>) {
        self.cfg.rope_scaling = scaling;
        self.rope.set_scaling(scaling);
        self.invalidate_model_id();
    }

    /// 64-битный отпечаток (fingerprint) весов модели.
    /// Последовательно передаёт в хэшер полные байтовые срезы всех матриц и параметров модели.
    pub fn weights_fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();

        #[inline]
        fn hash_raw_bytes<T: Copy>(slice: &[T], h: &mut impl Hasher) {
            let byte_len = std::mem::size_of_val(slice);
            let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
            h.write(bytes);
        }

        let tok_data = self.tok_emb.weight.data();
        hash_raw_bytes(&tok_data, &mut hasher);

        let norm_data = self.norm.gamma.data();
        hash_raw_bytes(&norm_data, &mut hasher);

        fn hash_tensor(t: &tl_tensor::Tensor, h: &mut impl Hasher) {
            let d = t.data();
            hash_raw_bytes(&d, h);
        }

        fn hash_linear(lin: &tl_nn::Linear, h: &mut impl Hasher) {
            hash_tensor(&lin.weight, h);
            if let Some(bias) = &lin.bias {
                hash_tensor(bias, h);
            }
        }

        for (l_idx, b) in self.blocks.iter().enumerate() {
            l_idx.hash(&mut hasher);
            hash_tensor(&b.attn_norm.gamma, &mut hasher);
            hash_linear(&b.attn.wq, &mut hasher);
            hash_linear(&b.attn.wk, &mut hasher);
            hash_linear(&b.attn.wv, &mut hasher);
            hash_linear(&b.attn.wo, &mut hasher);

            hash_tensor(&b.ffn_norm.gamma, &mut hasher);
            hash_linear(&b.ffn.w1, &mut hasher);
            hash_linear(&b.ffn.w2, &mut hasher);
            hash_linear(&b.ffn.w3, &mut hasher);
        }

        if let Some(copy) = &self.copy {
            hash_tensor(&copy.wq.weight, &mut hasher);
            if let Some(b) = &copy.wq.bias {
                hash_tensor(b, &mut hasher);
            }
            hash_tensor(&copy.wk.weight, &mut hasher);
            if let Some(b) = &copy.wk.bias {
                hash_tensor(b, &mut hasher);
            }
            hash_tensor(&copy.gate.weight, &mut hasher);
            if let Some(b) = &copy.gate.bias {
                hash_tensor(b, &mut hasher);
            }
            copy.dim.hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Уникальный 64-битный идентификатор модели, объединяющий архитектуру и фактические веса.
    /// Результат автоматически мемоизируется в атомарном кэше при первом обращении,
    /// исключая повторный дорогостоящий обход весов при создании сессий.
    pub fn model_id(&self) -> u64 {
        if let Some(id) = self.precomputed_model_id.get() {
            return id;
        }
        if let Some(id) = self.cached_model_id.get() {
            return id;
        }
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.cfg.model_id().hash(&mut hasher);
        self.weights_fingerprint().hash(&mut hasher);
        let id = hasher.finish();
        self.cached_model_id.set(id);
        id
    }

    /// Сбрасывает закэшированный идентификатор модели при изменении весов или конфигурации.
    pub fn invalidate_model_id(&self) {
        self.precomputed_model_id.set(None);
        self.cached_model_id.clear();
    }

    /// Сбрасывает динамический кэш отпечатка (доступно по неизменяемой ссылке &self).
    pub fn reset_cached_model_id(&self) {
        self.cached_model_id.clear();
    }

    /// Предварительно вычисляет и кэширует идентификатор модели, исключая повторный обход весов.
    pub fn with_precomputed_model_id(self) -> Self {
        let id = self.model_id();
        self.precomputed_model_id.set(Some(id));
        self.cached_model_id.set(id);
        self
    }

    /// Подготавливает модель для высокопроизводительного инференса (кэширует идентификатор модели).
    pub fn prepare_for_inference(self) -> Self {
        self.with_precomputed_model_id()
    }

    /// Явно задаёт фиксированный идентификатор модели для префиксного кэша.
    pub fn with_model_id(self, model_id: u64) -> Self {
        self.precomputed_model_id.set(Some(model_id));
        self.cached_model_id.set(model_id);
        self
    }

    /// Переносит параметры на видеокарту: дальше прямой и обратный проходы и шаг
    /// оптимизатора считаются там. Ошибка — если видеокарты нет.
    pub fn to_gpu(&self) -> Result<String, String> {
        let name = tl_tensor::gpu::available()?;
        for p in self.parameters() {
            p.to_gpu();
        }
        Ok(name)
    }

    /// Переносит модель обратно в оперативную память хоста (CPU), освобождая видеопамять.
    pub fn to_cpu(&self) {
        for p in self.parameters() {
            p.move_to_cpu();
        }
    }

    /// Переносит первые `n_gpu_layers` слоев (и входные эмбеддинги) на видеокарту.
    /// Остальные слои остаются на CPU, обеспечивая гибридный инференс (Hybrid CPU/GPU)
    /// для оборудования с ограниченным объемом VRAM (например, GTX 1650 4GB).
    pub fn to_hybrid_gpu(&self, n_gpu_layers: usize) -> Result<String, String> {
        let n = n_gpu_layers.min(self.blocks.len());
        if n == 0 {
            self.to_cpu();
            return Ok("cpu".to_string());
        }
        let name = tl_tensor::gpu::available()?;
        self.tok_emb.weight.to_gpu();
        for (i, block) in self.blocks.iter().enumerate() {
            if i < n {
                block.to_gpu();
            } else {
                block.to_cpu();
            }
        }
        if n == self.blocks.len() {
            self.norm.gamma.to_gpu();
            if let Some(copy) = &self.copy {
                copy.to_gpu();
            }
        } else {
            self.norm.gamma.move_to_cpu();
            if let Some(copy) = &self.copy {
                copy.to_cpu();
            }
        }
        Ok(name)
    }

    /// Добавляет копирующую голову к уже обученной модели (если её ещё нет).
    /// Затвор сначала почти закрыт, так что поведение модели почти не меняется.
    pub fn with_copy_head(mut self, rng: &mut Rng) -> Model {
        if self.copy.is_none() {
            self.cfg.copy_head = true;
            self.copy = Some(CopyHead::new(&self.cfg, rng));
            self.invalidate_model_id();
        }
        self
    }

    /// Логиты следующего токена для каждой позиции.
    /// `ids` — `batch` последовательностей одной длины подряд; результат [B, T, V].
    pub fn forward(&self, ids: &[usize], batch: usize) -> Tensor {
        let h = self.forward_hidden(ids, batch);
        // выход использует ту же матрицу, что и вход: токен, похожий на вектор x, получает высокий логит
        let mut logits = h.matmul(&self.tok_emb.weight.transpose());
        if let Some(cap) = self.cfg.final_logit_soft_cap {
            if cap > 0.0 {
                logits = logits.soft_cap(cap);
            }
        }
        match &self.copy {
            Some(copy) => copy.forward(&h, &logits, ids),
            None => logits,
        }
    }

    /// Возвращает нормализованные скрытые состояния после всех блоков трансформера [B, T, D].
    pub fn forward_hidden(&self, ids: &[usize], batch: usize) -> Tensor {
        assert!(batch > 0 && ids.len().is_multiple_of(batch), "ids length {} is not a multiple of batch {batch}", ids.len());
        let t = ids.len() / batch;
        assert!(
            t <= self.cfg.max_seq_len,
            "sequence length {t} exceeds max_seq_len {}",
            self.cfg.max_seq_len
        );
        let mut x = self.tok_emb.forward(ids).reshape(&[batch, t, self.cfg.d_model]);
        if let Some(first) = self.blocks.first() {
            if x.is_gpu() && !first.is_gpu() {
                x = x.to_cpu();
            } else if !x.is_gpu() && first.is_gpu() {
                x.to_gpu();
            }
        }
        for (i, block) in self.blocks.iter().enumerate() {
            if i > 0 {
                let prev_gpu = self.blocks[i - 1].is_gpu();
                let cur_gpu = block.is_gpu();
                if prev_gpu && !cur_gpu {
                    x = x.to_cpu();
                } else if !prev_gpu && cur_gpu {
                    x.to_gpu();
                }
            }
            x = block.forward(&x, &self.rope);
        }
        if let Some(last) = self.blocks.last() {
            let last_gpu = last.is_gpu();
            let norm_gpu = self.norm.gamma.is_gpu();
            if last_gpu && !norm_gpu {
                x = x.to_cpu();
            } else if !last_gpu && norm_gpu {
                x.to_gpu();
            }
        }
        self.norm.forward(&x)
    }

    /// Средняя кросс-энтропия предсказания `targets` (обычно это `ids`, сдвинутые на один токен).
    /// Для длинных последовательностей без копирующей головы автоматически использует
    /// Chunked Cross-Entropy, предотвращая материализацию гигантского тензора логитов.
    pub fn loss(&self, ids: &[usize], targets: &[usize], batch: usize) -> Tensor {
        assert_eq!(ids.len(), targets.len(), "ids and targets must have the same length");
        if ids.len() > 4096 && self.copy.is_none() {
            return self.chunked_loss(ids, targets, batch, 1024);
        }
        let logits = self.forward(ids, batch);
        logits.reshape(&[ids.len(), self.cfg.vocab_size]).cross_entropy(targets)
    }

    /// Вычисляет кросс-энтропию по чанкам (Chunked Cross-Entropy), избегая одновременной
    /// материализации логитов словаря [B * T, V] для всей последовательности.
    /// Это существенно снижает пик памяти и ускоряет обучение на больших контекстах.
    pub fn chunked_loss(
        &self,
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        chunk_size: usize,
    ) -> Tensor {
        assert_eq!(ids.len(), targets.len(), "ids and targets must have the same length");
        assert!(batch > 0 && ids.len().is_multiple_of(batch), "ids length {} is not a multiple of batch {batch}", ids.len());
        assert!(chunk_size > 0, "chunk_size must be positive");

        if self.copy.is_some() || ids.len() <= chunk_size {
            let logits = self.forward(ids, batch);
            return logits.reshape(&[ids.len(), self.cfg.vocab_size]).cross_entropy(targets);
        }

        let counted_total = targets.iter().filter(|&&tgt| tgt != tl_tensor::IGNORE).count();
        if counted_total == 0 {
            return Tensor::zeros(&[1]);
        }

        let h = self.forward_hidden(ids, batch).reshape(&[ids.len(), self.cfg.d_model]);
        let w_t = self.tok_emb.weight.transpose();
        let mut total_loss = None;

        for start in (0..ids.len()).step_by(chunk_size) {
            let cur_len = chunk_size.min(ids.len() - start);
            let chunk_targets = &targets[start..start + cur_len];
            let counted_chunk = chunk_targets.iter().filter(|&&tgt| tgt != tl_tensor::IGNORE).count();
            if counted_chunk == 0 {
                continue;
            }

            let h_chunk = h.slice_rows(start, cur_len);
            let mut logits_chunk = h_chunk.matmul(&w_t);
            if let Some(cap) = self.cfg.final_logit_soft_cap {
                if cap > 0.0 {
                    logits_chunk = logits_chunk.soft_cap(cap);
                }
            }

            let loss_chunk = logits_chunk.cross_entropy(chunk_targets);
            let chunk_weight = counted_chunk as f32 / counted_total as f32;
            let weighted_loss = loss_chunk.mul_scalar(chunk_weight);

            total_loss = match total_loss {
                None => Some(weighted_loss),
                Some(prev) => Some(prev.add(&weighted_loss)),
            };
        }

        total_loss.unwrap_or_else(|| Tensor::zeros(&[1]))
    }

    /// Логиты следующего токена после `context` (берутся последние max_seq_len токенов).
    /// Полный пересчёт без кэша; для генерации быстрее [`Session`].
    pub fn next_token_logits(&self, context: &[usize]) -> Vec<f32> {
        assert!(!context.is_empty(), "context must not be empty");
        let start = context.len().saturating_sub(self.cfg.max_seq_len);
        let ctx = &context[start..];
        let logits = tl_tensor::no_grad(|| self.forward(ctx, 1)).to_vec();
        let v = self.cfg.vocab_size;
        logits[(ctx.len() - 1) * v..].to_vec()
    }

    /// Прогоняет новые токены `ids` с учётом кэша и возвращает логиты после последнего из них.
    pub fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        assert!(!ids.is_empty(), "ids must not be empty");
        assert!(
            cache.len() + ids.len() <= self.cfg.max_seq_len,
            "context of {} tokens exceeds max_seq_len {}",
            cache.len() + ids.len(),
            self.cfg.max_seq_len
        );
        let (t, d) = (ids.len(), self.cfg.d_model);
        tl_tensor::no_grad(|| {
            let mut x = self.tok_emb.forward(ids).reshape(&[1, t, d]);
            if let Some(first) = self.blocks.first() {
                if x.is_gpu() && !first.is_gpu() {
                    x = x.to_cpu();
                } else if !x.is_gpu() && first.is_gpu() {
                    x.to_gpu();
                }
            }
            for (i, (block, layer)) in self.blocks.iter().zip(&mut cache.layers).enumerate() {
                if i > 0 {
                    let prev_gpu = self.blocks[i - 1].is_gpu();
                    let cur_gpu = block.is_gpu();
                    if prev_gpu && !cur_gpu {
                        x = x.to_cpu();
                    } else if !prev_gpu && cur_gpu {
                        x.to_gpu();
                    }
                }
                x = block.forward_cached(&x, &self.rope, layer);
            }
            // логиты нужны только для последней позиции: [1, D] · Eᵀ, без транспонирования всей E
            let last = Tensor::from_vec(x.data()[(t - 1) * d..].to_vec(), &[1, d]);
            if self.norm.gamma.is_gpu() {
                last.to_gpu();
            }
            let h_last = self.norm.forward(&last);
            let hv = h_last.to_vec();
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            tl_tensor::gemm(&hv, false, &self.tok_emb.weight.data(), true, &mut logits, 1, d, self.cfg.vocab_size);
            if let Some(cap) = self.cfg.final_logit_soft_cap {
                if cap > 0.0 {
                    for l in &mut logits {
                        *l = cap * (*l / cap).tanh();
                    }
                }
            }
            match &self.copy {
                Some(copy) => {
                    if let Some(last_block) = self.blocks.last() {
                        let last_gpu = last_block.is_gpu();
                        let norm_gpu = self.norm.gamma.is_gpu();
                        if last_gpu && !norm_gpu {
                            x = x.to_cpu();
                        } else if !last_gpu && norm_gpu {
                            x.to_gpu();
                        }
                    }
                    copy.append(&self.norm.forward(&x), ids, &mut cache.copy);
                    copy.last(&h_last, &logits, &cache.copy)
                }
                None => logits,
            }
        })
    }

    /// Прогоняет новые токены `ids` с учётом кэша и возвращает скрытые состояния `h` [t, d] и стартовую позицию.
    pub fn forward_cached_hidden(&self, ids: &[usize], cache: &mut KvCache) -> (Vec<f32>, usize) {
        assert!(!ids.is_empty(), "ids must not be empty");
        assert!(
            cache.len() + ids.len() <= self.cfg.max_seq_len,
            "context of {} tokens exceeds max_seq_len {}",
            cache.len() + ids.len(),
            self.cfg.max_seq_len
        );
        let (t, d) = (ids.len(), self.cfg.d_model);
        let start = cache.len();
        let h_data = tl_tensor::no_grad(|| {
            let mut x = self.tok_emb.forward(ids).reshape(&[1, t, d]);
            if let Some(first) = self.blocks.first() {
                if x.is_gpu() && !first.is_gpu() {
                    x = x.to_cpu();
                } else if !x.is_gpu() && first.is_gpu() {
                    x.to_gpu();
                }
            }
            for (i, (block, layer)) in self.blocks.iter().zip(&mut cache.layers).enumerate() {
                if i > 0 {
                    let prev_gpu = self.blocks[i - 1].is_gpu();
                    let cur_gpu = block.is_gpu();
                    if prev_gpu && !cur_gpu {
                        x = x.to_cpu();
                    } else if !prev_gpu && cur_gpu {
                        x.to_gpu();
                    }
                }
                x = block.forward_cached(&x, &self.rope, layer);
            }
            if let Some(last) = self.blocks.last() {
                let last_gpu = last.is_gpu();
                let norm_gpu = self.norm.gamma.is_gpu();
                if last_gpu && !norm_gpu {
                    x = x.to_cpu();
                } else if !last_gpu && norm_gpu {
                    x.to_gpu();
                }
            }
            let h = self.norm.forward(&x);
            if let Some(copy) = &self.copy {
                copy.append(&h, ids, &mut cache.copy);
            }
            h.to_vec()
        });
        (h_data, start)
    }

    /// Вычисляет логиты для вектора скрытого состояния `hv` [D] на позиции `pos`.
    pub fn logits_for_h(&self, hv: &[f32], cache: &KvCache, pos: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        tl_tensor::gemm(hv, false, &self.tok_emb.weight.data(), true, &mut logits, 1, d, self.cfg.vocab_size);
        if let Some(cap) = self.cfg.final_logit_soft_cap {
            if cap > 0.0 {
                for l in &mut logits {
                    *l = cap * (*l / cap).tanh();
                }
            }
        }
        match &self.copy {
            Some(copy) => {
                let h_pos = Tensor::from_vec(hv.to_vec(), &[1, d]);
                copy.at_pos(&h_pos, &logits, &cache.copy, pos)
            }
            None => logits,
        }
    }

    /// Прогоняет новые токены `ids` с учётом кэша и возвращает логиты для КАЖДОЙ позиции из `ids`.
    pub fn forward_cached_all(&self, ids: &[usize], cache: &mut KvCache) -> Vec<Vec<f32>> {
        let (h_data, start) = self.forward_cached_hidden(ids, cache);
        let (t, d) = (ids.len(), self.cfg.d_model);
        (0..t)
            .map(|p| {
                let hv = &h_data[p * d..(p + 1) * d];
                self.logits_for_h(hv, cache, start + p)
            })
            .collect()
    }

    /// Плотное семантическое векторное представление (dense semantic embedding) токенов:
    /// среднее пулирование (mean-pooling) скрытых состояний последнего слоя с L2-нормализацией.
    pub fn embed_tokens(&self, ids: &[usize]) -> Vec<f32> {
        if ids.is_empty() {
            return vec![0.0f32; self.cfg.d_model];
        }
        let t = ids.len().min(self.cfg.max_seq_len);
        let ctx = &ids[ids.len() - t..];
        let d = self.cfg.d_model;
        let mut cache = KvCache::new(&self.cfg);
        let (hidden, _) = self.forward_cached_hidden(ctx, &mut cache);
        let mut emb = vec![0.0f32; d];
        for step in 0..t {
            for j in 0..d {
                emb[j] += hidden[step * d + j];
            }
        }
        let norm = (emb.iter().map(|&x| x * x).sum::<f32>()).sqrt().max(1e-12);
        for x in &mut emb {
            *x /= norm;
        }
        emb
    }

    /// Выполняет один шаг декодирования с использованием PagedKvCache и BlockPool.
    pub fn forward_paged_step(
        &self,
        tok: usize,
        cache: &mut PagedKvCache,
        pool: &mut BlockPool,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let (t, _v) = (1, self.cfg.vocab_size);
        tl_tensor::no_grad(|| {
            let mut x = self.tok_emb.forward(&[tok]).reshape(&[1, t, d]);
            if let Some(first) = self.blocks.first() {
                if x.is_gpu() && !first.is_gpu() {
                    x = x.to_cpu();
                } else if !x.is_gpu() && first.is_gpu() {
                    x.to_gpu();
                }
            }
            for (i, (block, layer)) in self.blocks.iter().zip(&mut cache.layers).enumerate() {
                if i > 0 {
                    let prev_gpu = self.blocks[i - 1].is_gpu();
                    let cur_gpu = block.is_gpu();
                    if prev_gpu && !cur_gpu {
                        x = x.to_cpu();
                    } else if !prev_gpu && cur_gpu {
                        x.to_gpu();
                    }
                }
                x = block.forward_paged(&x, &self.rope, layer, pool);
            }
            if let Some(last) = self.blocks.last() {
                let last_gpu = last.is_gpu();
                let norm_gpu = self.norm.gamma.is_gpu();
                if last_gpu && !norm_gpu {
                    x = x.to_cpu();
                } else if !last_gpu && norm_gpu {
                    x.to_gpu();
                }
            }
            let h = self.norm.forward(&x);
            let mut logits = h.matmul(&self.tok_emb.weight.transpose()).to_vec();
            if let Some(cap) = self.cfg.final_logit_soft_cap {
                if cap > 0.0 {
                    for l in &mut logits {
                        *l = cap * (*l / cap).tanh();
                    }
                }
            }
            match &self.copy {
                Some(copy) => {
                    let h_last = Tensor::from_vec(h.to_vec(), &[1, d]);
                    copy.append(&h, &[tok], &mut cache.copy);
                    copy.last(&h_last, &logits, &cache.copy)
                }
                None => logits,
            }
        })
    }
}

/// Сеанс генерации: помнит токены и KV-кэш. Когда контекст переполняется,
/// кэш строится заново по последним 3/4 окна (RoPE привязан к позициям, сдвинуть кэш нельзя).
pub struct Session<'m> {
    model: &'m Model,
    cache: KvCache,
    tokens: Vec<usize>,
    last_logits: Option<Vec<f32>>,
    model_id: u64,
}

impl<'m> Session<'m> {
    pub fn new(model: &'m Model) -> Session<'m> {
        let model_id = model.model_id();
        Session {
            model,
            cache: KvCache::new(&model.cfg),
            tokens: Vec::new(),
            last_logits: None,
            model_id,
        }
    }

    /// Закэшированный идентификатор модели для префиксного кэша.
    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    /// Обновляет закэшированный идентификатор модели.
    pub fn refresh_model_id(&mut self) {
        self.model_id = self.model.model_id();
    }

    /// Позволяет явно переопределить идентификатор модели в сессии.
    pub fn with_model_id(mut self, model_id: u64) -> Self {
        self.model_id = model_id;
        self
    }

    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// Откатывает сессию и KV-кэш до `new_len` токенов.
    /// Корректно учитывает смещение кэша после переполнения контекста (rebuilding tail).
    pub fn rollback(&mut self, new_len: usize) {
        if new_len < self.tokens.len() {
            let cache_start = self.tokens.len().saturating_sub(self.cache.len());
            self.tokens.truncate(new_len);
            let new_cache_len = new_len.saturating_sub(cache_start);
            self.cache.truncate(new_cache_len, self.model.cfg.head_dim());
            self.last_logits = None;
        }
    }

    /// Добавляет токены и возвращает логиты следующего токена.
    pub fn feed(&mut self, ids: &[usize]) -> Vec<f32> {
        self.tokens.extend_from_slice(ids);
        let max = self.model.cfg.max_seq_len;
        let logits = if !self.cache.is_empty() && self.cache.len() + ids.len() <= max {
            self.model.forward_cached(ids, &mut self.cache)
        } else {
            let keep = if ids.len() > max * 3 / 4 { max } else { max * 3 / 4 }.min(self.tokens.len());
            self.cache = KvCache::new(&self.model.cfg);
            let tail = &self.tokens[self.tokens.len() - keep..];
            self.model.forward_cached(tail, &mut self.cache)
        };
        self.last_logits = Some(logits.clone());
        logits
    }

    /// Выполняет prefill с использованием префиксного кэша (Prefix Caching).
    pub fn feed_with_prefix_cache(
        &mut self,
        prefix_cache: &mut crate::PrefixKvCache,
        new_tokens: &[usize],
    ) -> Vec<f32> {
        let model_id = self.model_id;
        if self.tokens.is_empty() {
            if let Some((matched_len, cached_kv, cached_logits)) =
                prefix_cache.match_longest_for_model(model_id, new_tokens)
            {
                if matched_len > 0 {
                    self.cache = cached_kv;
                    self.tokens.extend_from_slice(&new_tokens[..matched_len]);
                    let suffix = &new_tokens[matched_len..];

                    let res = if suffix.is_empty() {
                        if let Some(logits) = cached_logits {
                            self.last_logits = Some(logits.clone());
                            logits
                        } else {
                            let last_tok = new_tokens[matched_len - 1];
                            self.rollback(matched_len - 1);
                            self.feed(&[last_tok])
                        }
                    } else {
                        self.feed(suffix)
                    };

                    prefix_cache.insert_for_model(
                        model_id,
                        &self.tokens,
                        &self.cache,
                        self.last_logits.as_deref(),
                    );
                    return res;
                }
            }
        }
        let res = self.feed(new_tokens);
        prefix_cache.insert_for_model(
            model_id,
            &self.tokens,
            &self.cache,
            self.last_logits.as_deref(),
        );
        res
    }

    /// Генерирует до `max_new` токенов со спекулятивным суффиксным поиском (Prompt Lookup).
    /// Возвращает `(сгенерированные_токены, число_проходов_модели)`.
    /// При жадном выборе результат строго совпадает с классическим покоординатным выводом,
    /// но выполняется в 2-4 раза быстрее при повторении контекста (цитаты, термины, факты).
    pub fn generate_with_lookup(
        &mut self,
        max_new: usize,
        stop: Option<usize>,
        min_match: usize,
        max_draft: usize,
    ) -> (Vec<usize>, usize) {
        self.generate_with_lookup_cb(max_new, stop, min_match, max_draft, |_| {})
    }

    /// Генерирует токены со спекулятивным суффиксным поиском, вызывая `on_token` для каждого подтверждённого токена.
    pub fn generate_with_lookup_cb(
        &mut self,
        max_new: usize,
        stop: Option<usize>,
        min_match: usize,
        max_draft: usize,
        mut on_token: impl FnMut(usize),
    ) -> (Vec<usize>, usize) {
        let mut drafter = PromptLookup::from_prompt(&self.tokens, min_match, max_draft);
        let mut out = Vec::new();
        let mut model_steps = 0;

        if self.tokens.is_empty() || max_new == 0 {
            return (out, model_steps);
        }

        let mut cur_logits = if let Some(logits) = self.last_logits.take() {
            logits
        } else if self.cache.is_empty() {
            model_steps += 1;
            let ids = self.tokens.clone();
            self.tokens.clear();
            self.feed(&ids)
        } else {
            let last_tok = *self.tokens.last().unwrap();
            let len = self.tokens.len();
            self.rollback(len - 1);
            model_steps += 1;
            self.feed(&[last_tok])
        };

        while out.len() < max_new {
            let next_tok = greedy_no_repeat(&cur_logits, &out);
            if Some(next_tok) == stop {
                break;
            }

            out.push(next_tok);
            on_token(next_tok);
            drafter.append(next_tok);
            if out.len() >= max_new {
                self.feed(&[next_tok]);
                model_steps += 1;
                break;
            }

            let draft = drafter.propose();

            match draft {
                Some(draft_tokens)
                    if !draft_tokens.is_empty()
                        && self.cache.len() + draft_tokens.len() < self.model.cfg.max_seq_len =>
                {
                    let mut candidate = vec![next_tok];
                    let k = draft_tokens.len().min(max_new - out.len());
                    candidate.extend_from_slice(&draft_tokens[..k]);

                    let start_tok_len = self.tokens.len();
                    self.tokens.extend_from_slice(&candidate);
                    let (h_data, start_pos) = self.model.forward_cached_hidden(&candidate, &mut self.cache);
                    model_steps += 1;
                    let d = self.model.cfg.d_model;

                    let mut accepted = 0;

                    for i in 0..k {
                        let hv = &h_data[i * d..(i + 1) * d];
                        let logits_i = self.model.logits_for_h(hv, &self.cache, start_pos + i);
                        let predicted = greedy_no_repeat(&logits_i, &out);
                        if Some(predicted) == stop {
                            self.rollback(start_tok_len + 1 + accepted);
                            return (out, model_steps);
                        }

                        if predicted == candidate[i + 1] {
                            out.push(predicted);
                            on_token(predicted);
                            drafter.append(predicted);
                            accepted += 1;
                        } else {
                            out.push(predicted);
                            on_token(predicted);
                            drafter.append(predicted);
                            // Валидными в кэше остаются next_tok и все принятые до этого драфты (всего 1 + accepted токенов)
                            self.rollback(start_tok_len + 1 + accepted);
                            if out.len() < max_new {
                                model_steps += 1;
                                cur_logits = self.feed(&[predicted]);
                            }
                            break;
                        }
                    }

                    if accepted == k {
                        let hv = &h_data[k * d..(k + 1) * d];
                        cur_logits = self.model.logits_for_h(hv, &self.cache, start_pos + k);
                    }
                }
                _ => {
                    model_steps += 1;
                    cur_logits = self.feed(&[next_tok]);
                }
            }
        }

        (out, model_steps)
    }

    /// Выполняет спекулятивную генерацию токенов с использованием отдельной черновой модели `draft`.
    ///
    /// Результат в жадном режиме строго идентичен последовательной генерации целевой моделью,
    /// но выполняется значительно быстрее за счёт параллельной верификации k токенов.
    pub fn generate_speculative(
        &mut self,
        draft: &mut Session<'_>,
        max_new: usize,
        stop: Option<usize>,
        k: usize,
    ) -> (Vec<usize>, SpeculativeStats) {
        speculative::generate_speculative(self, draft, max_new, stop, k)
    }

    /// Выполняет спекулятивную генерацию токенов с черновой моделью и обратным вызовом `on_token`.
    pub fn generate_speculative_cb(
        &mut self,
        draft: &mut Session<'_>,
        max_new: usize,
        stop: Option<usize>,
        k: usize,
        on_token: impl FnMut(usize),
    ) -> (Vec<usize>, SpeculativeStats) {
        speculative::generate_speculative_cb(self, draft, max_new, stop, k, on_token)
    }
}

impl Model {
    /// Параметры с устойчивыми именами: по ним сохраняются и загружаются веса.
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut ps = vec![("tok_emb".to_string(), self.tok_emb.weight.clone())];
        for (i, b) in self.blocks.iter().enumerate() {
            ps.extend(b.named_parameters(&format!("blocks.{i}")));
        }
        ps.push(("norm.gamma".to_string(), self.norm.gamma.clone()));
        ps.extend(self.copy.iter().flat_map(|c| c.named_parameters()));
        ps
    }
}

impl Module for Model {
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|(_, t)| t).collect()
    }
}

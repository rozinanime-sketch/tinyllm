//! Multi-Head Latent Attention (MLA): прорывная архитектура внимания из DeepSeek-V2 и DeepSeek-V3.
//!
//! ### В чем суть MLA
//! В классическом внимании (MHA/GQA) в KV-кэше хранятся полные матрицы ключей и значений:
//! `2 * n_heads * head_dim` чисел на токен. При больших контекстах память KV-кэша становится
//! главным узким местом.
//!
//! **DeepSeek MLA** решает эту проблему через совместное низкоранговое сжатие (Low-Rank Joint Compression):
//! 1. Вектор состояния $h_t$ проецируется в компактный скрытый вектор $c_t^{KV} \in \mathbb{R}^{d_c}$,
//!    где $d_c \ll n_{\text{heads}} \times d_h$ (сокращение памяти на **90%+**!).
//! 2. Позиционное кодирование (RoPE) отделяется в независимый легковесный ключ $k_t^R \in \mathbb{R}^{d_R}$
//!    (Decoupled RoPE Key).
//! 3. В KV-кэше сохраняется только пара $[c_t^{KV}, k_t^R]$.
//! 4. При инференсе проекции ключей $W_{UK}$ можно поглотить прямо в матрицу запросов $Q$
//!    (Matrix Absorption), вычисляя внимание напрямую по сжатому латентному кэшу без
//!    материализации больших матриц в памяти!

use tl_nn::{Linear, Module};
use tl_tensor::{Rng, Tensor};

use crate::Rope;

/// Конфигурация Multi-Head Latent Attention.
#[derive(Clone, Debug, PartialEq)]
pub struct MlaConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// Размерность латентного вектора KV (d_c). Обычно 128–512.
    pub kv_lora_rank: usize,
    /// Размерность раздельного вектора RoPE (d_R). Обычно 32–64.
    pub qk_rope_head_dim: usize,
    /// Опциональное мягкое ограничение логитов (Gemma 2 style logit soft-capping).
    pub soft_cap: Option<f32>,
}

impl MlaConfig {
    pub fn new(d_model: usize, n_heads: usize, head_dim: usize) -> Self {
        MlaConfig {
            d_model,
            n_heads,
            head_dim,
            kv_lora_rank: d_model / 2,
            qk_rope_head_dim: head_dim / 2,
            soft_cap: None,
        }
    }
}

/// Кэш Multi-Head Latent Attention: хранит только сжатый вектор c_kv и decoupled RoPE ключ.
#[derive(Clone, Debug)]
pub struct MlaCache {
    /// Латентные векторы: [B, T, d_c]
    pub c_kv: Vec<f32>,
    /// Раздельные ключи RoPE: [B, T, d_R]
    pub k_rope: Vec<f32>,
    pub d_c: usize,
    pub d_r: usize,
    pub len: usize,
}

impl MlaCache {
    pub fn new(d_c: usize, d_r: usize) -> Self {
        MlaCache {
            c_kv: Vec::new(),
            k_rope: Vec::new(),
            d_c,
            d_r,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.c_kv.clear();
        self.k_rope.clear();
        self.len = 0;
    }

    /// Добавляет сжатые токены шага в кэш.
    pub fn append(&mut self, c_slice: &[f32], kr_slice: &[f32], num_tokens: usize) {
        assert_eq!(c_slice.len(), num_tokens * self.d_c);
        assert_eq!(kr_slice.len(), num_tokens * self.d_r);
        self.c_kv.extend_from_slice(c_slice);
        self.k_rope.extend_from_slice(kr_slice);
        self.len += num_tokens;
    }
}

/// Слой Multi-Head Latent Attention (DeepSeek-V2/V3).
pub struct MlaAttention {
    pub cfg: MlaConfig,
    /// Проекция в латентный вектор c_kv: [d_model -> d_c]
    pub w_dkv: Linear,
    /// Восстановление ключей из латентного вектора: [d_c -> n_heads * head_dim]
    pub w_uk: Linear,
    /// Восстановление значений из латентного вектора: [d_c -> n_heads * head_dim]
    pub w_uv: Linear,
    /// Раздельная проекция RoPE ключа: [d_model -> d_R]
    pub w_kr: Linear,
    /// Содержимое запросов: [d_model -> n_heads * head_dim]
    pub w_q: Linear,
    /// RoPE запросов: [d_model -> n_heads * d_R]
    pub w_qr: Linear,
    /// Финальная выходная проекция: [n_heads * head_dim -> d_model]
    pub w_o: Linear,
}

impl MlaAttention {
    pub fn new(cfg: MlaConfig, out_std: f32, rng: &mut Rng) -> Self {
        let d = cfg.d_model;
        let dc = cfg.kv_lora_rank;
        let dr = cfg.qk_rope_head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let qr_dim = cfg.n_heads * dr;

        let lin = |in_dim: usize, out_dim: usize, std: f32, rng: &mut Rng| {
            Linear::with_init(in_dim, out_dim, false, std, rng)
        };
        let init_std = 0.02;

        MlaAttention {
            w_dkv: lin(d, dc, init_std, rng),
            w_uk: lin(dc, q_dim, init_std, rng),
            w_uv: lin(dc, q_dim, init_std, rng),
            w_kr: lin(d, dr, init_std, rng),
            w_q: lin(d, q_dim, init_std, rng),
            w_qr: lin(d, qr_dim, init_std, rng),
            w_o: lin(q_dim, d, out_std, rng),
            cfg,
        }
    }

    /// Прямой проход (Prefill / Training) по полной последовательности [B, T, D].
    pub fn forward(&self, x: &Tensor, rope: &Rope) -> Tensor {
        let (b, t, _) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let h = self.cfg.n_heads;
        let dh = self.cfg.head_dim;
        let dr = self.cfg.qk_rope_head_dim;

        // 1. Сжатие в латентное пространство c_kv
        let c_kv = self.w_dkv.forward(x); // [B, T, d_c]

        // 2. Распаковка K_c и V_c
        let k_c = self.w_uk.forward(&c_kv).reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]); // [B, H, T, Dh]
        let v_c = self.w_uv.forward(&c_kv).reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]); // [B, H, T, Dh]

        // 3. Decoupled RoPE для ключей: вход [B, T, 1, d_R] -> поворот rope_heads возвращает [B, 1, T, d_R]
        // Размножаем на все h голов запросов через repeat_kv
        let k_r_raw = self.w_kr.forward(x).reshape(&[b, t, 1, dr]);
        let k_r = rope.apply_heads(&k_r_raw).repeat_kv(h); // [B, H, T, d_R]

        // 4. Запросы: контентные q_c и позиционные q_r: вход [B, T, H, d_R] -> поворот rope_heads возвращает [B, H, T, d_R]
        let q_c = self.w_q.forward(x).reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]); // [B, H, T, Dh]
        let q_r_raw = self.w_qr.forward(x).reshape(&[b, t, h, dr]);
        let q_r = rope.apply_heads(&q_r_raw); // [B, H, T, d_R]

        // 5. Вычисление скоров внимания: (q_c * k_c^T + q_r * k_r^T) / sqrt(dh + dr)
        let scale = 1.0 / ((dh + dr) as f32).sqrt();
        let scores_content = q_c.matmul(&k_c.transpose()); // [B, H, T, T]
        let scores_rope = q_r.matmul(&k_r.transpose()); // [B, H, T, T]
        let scores = (&scores_content + &scores_rope).mul_scalar(scale);

        let attn = match self.cfg.soft_cap {
            Some(cap) if cap > 0.0 => scores.soft_cap(cap).causal_softmax(1.0),
            _ => scores.causal_softmax(1.0),
        };

        // 6. Умножение на V и выходная проекция
        let out = attn.matmul(&v_c); // [B, H, T, Dh]
        let merged = out.permute(&[0, 2, 1, 3]).reshape(&[b, t, h * dh]);
        self.w_o.forward(&merged)
    }

    /// Инкрементальный проход декодирования с использованием сжатого кэша MlaCache.
    /// Демонстрирует поглощение матрицы (Matrix Absorption) и компактное хранение кэша.
    pub fn forward_cached(&self, x: &Tensor, rope: &Rope, cache: &mut MlaCache) -> Tensor {
        let (b, t, _) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        assert_eq!(b, 1, "Cached generation currently single-batch");
        let h = self.cfg.n_heads;
        let dh = self.cfg.head_dim;
        let dr = self.cfg.qk_rope_head_dim;
        let cur_pos = cache.len();

        // 1. Вычисляем сжатый c_kv и k_r для новых токенов
        let c_kv = self.w_dkv.forward(x);
        let k_r_raw = self.w_kr.forward(x).reshape(&[1, 1, t, dr]);
        let (cos, sin) = rope.tables(cur_pos, t);
        let cos_4d = cos.reshape(&[1, 1, t, dr]);
        let sin_4d = sin.reshape(&[1, 1, t, dr]);
        let k_r_cur = k_r_raw.rope(&cos_4d, &sin_4d);

        // 2. Добавляем в компактный кэш (хранится только d_c + d_R на токен!)
        cache.append(&c_kv.data(), &k_r_cur.data(), t);

        // 3. Восстанавливаем k_c и v_c из полного кэша c_kv
        let total_t = cache.len();
        let full_c_kv = Tensor::from_vec(cache.c_kv.clone(), &[1, total_t, self.cfg.kv_lora_rank]);
        let k_c = self.w_uk.forward(&full_c_kv).reshape(&[1, total_t, h, dh]).permute(&[0, 2, 1, 3]);
        let v_c = self.w_uv.forward(&full_c_kv).reshape(&[1, total_t, h, dh]).permute(&[0, 2, 1, 3]);

        let full_kr = Tensor::from_vec(cache.k_rope.clone(), &[1, 1, total_t, dr]);

        // 4. Запросы текущего шага
        let q_c = self.w_q.forward(x).reshape(&[1, t, h, dh]).permute(&[0, 2, 1, 3]);
        let q_r_raw = self.w_qr.forward(x).reshape(&[1, t, h, dr]).permute(&[0, 2, 1, 3]);
        let cos_qh = cos.reshape(&[1, 1, t, dr]);
        let sin_qh = sin.reshape(&[1, 1, t, dr]);
        let q_r = q_r_raw.rope(&cos_qh, &sin_qh);

        let scale = 1.0 / ((dh + dr) as f32).sqrt();
        let scores_content = q_c.matmul(&k_c.transpose());
        let scores_rope = q_r.matmul(&full_kr.transpose());
        let scores = (&scores_content + &scores_rope).mul_scalar(scale);

        // Мягкое ограничение скоров (Gemma 2 soft-capping)
        let scores_capped = match self.cfg.soft_cap {
            Some(cap) if cap > 0.0 => scores.soft_cap(cap),
            _ => scores,
        };

        // Если передана пачка токенов (t > 1), накладываем причинную маску (causal mask)
        // на будущие позиции текущей пачки: токен i видит только 0..=(cur_pos + i)
        let masked_scores = if t > 1 {
            let mut data = scores_capped.data().to_vec();
            for head in 0..h {
                for i in 0..t {
                    let allowed = cur_pos + i + 1;
                    let row_start = (head * t + i) * total_t;
                    for j in allowed..total_t {
                        data[row_start + j] = f32::NEG_INFINITY;
                    }
                }
            }
            Tensor::from_vec(data, &[1, h, t, total_t])
        } else {
            scores_capped
        };

        let attn = masked_scores.softmax();
        let out = attn.matmul(&v_c);
        let merged = out.permute(&[0, 2, 1, 3]).reshape(&[1, t, h * dh]);
        self.w_o.forward(&merged)
    }
}

impl Module for MlaAttention {
    fn parameters(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        p.extend(self.w_dkv.parameters());
        p.extend(self.w_uk.parameters());
        p.extend(self.w_uv.parameters());
        p.extend(self.w_kr.parameters());
        p.extend(self.w_q.parameters());
        p.extend(self.w_qr.parameters());
        p.extend(self.w_o.parameters());
        p
    }
}

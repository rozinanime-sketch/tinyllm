//! Инференс модели напрямую из 4-битных квантованных весов (Q4_0).
//!
//! Позволяет запускать 1B модель в оперативной памяти объёмом всего ~640 МБ вместо 4.1 ГБ
//! без распаковки весов в FP32, выполняя векторные умножения через AVX2+FMA прямо из
//! 4-битных полубайтов весов.

use std::path::Path;

use tl_nn::Rope;
use tl_tensor::QuantizedMatrixQ4;

use crate::checkpoint::CheckpointError;
use crate::{Config, KvCache, Model};

/// Линейный слой с квантованными 4-битными весами Q4_0 и опциональным FP32 смещением.
#[derive(Clone, Debug)]
pub struct QuantizedLinearQ4 {
    pub weight: QuantizedMatrixQ4,
    pub bias: Option<Vec<f32>>,
}

impl QuantizedLinearQ4 {
    pub fn new(weight: QuantizedMatrixQ4, bias: Option<Vec<f32>>) -> Self {
        Self { weight, bias }
    }

    /// Быстрое умножение y = x * W + bias через AVX2+FMA.
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.weight.matvec(x, out);
        if let Some(b) = &self.bias {
            for (o, bv) in out.iter_mut().zip(b) {
                *o += bv;
            }
        }
    }
}

/// Слой трансформера с 4-битными квантованными весами.
pub struct QuantizedBlockQ4 {
    pub attn_norm: Vec<f32>,
    pub wq: QuantizedLinearQ4,
    pub wk: QuantizedLinearQ4,
    pub wv: QuantizedLinearQ4,
    pub wo: QuantizedLinearQ4,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantizedLinearQ4,
    pub w_up: QuantizedLinearQ4,
    pub w_down: QuantizedLinearQ4,
}

/// Полноразмерная модель для инференса прямо из 4-битных квантованных весов (Q4_0).
pub struct QuantizedModel {
    pub cfg: Config,
    /// Таблица эмбеддингов токенов: [vocab_size, d_model].
    pub tok_emb: Vec<f32>,
    pub blocks: Vec<QuantizedBlockQ4>,
    pub norm: Vec<f32>,
    pub lm_head: QuantizedMatrixQ4,
    pub rope: Rope,
}

impl QuantizedModel {
    /// Создает квантованную модель из существующей модели `Model`.
    pub fn from_model(model: &Model) -> Self {
        let cfg = model.cfg.clone();
        let d = cfg.d_model;
        let dh = cfg.head_dim();
        let kv_dim = cfg.n_kv_heads * dh;

        let tok_emb = model.tok_emb.weight.data().to_vec();

        let blocks = model
            .blocks
            .iter()
            .map(|b| {
                let attn_norm = b.attn_norm.gamma.data().to_vec();
                let ffn_norm = b.ffn_norm.gamma.data().to_vec();

                let wq_mat = QuantizedMatrixQ4::from_f32(d, d, &b.attn.wq.weight.data());
                let wq_bias = b.attn.wq.bias.as_ref().map(|t| t.data().to_vec());

                let wk_mat = QuantizedMatrixQ4::from_f32(d, kv_dim, &b.attn.wk.weight.data());
                let wk_bias = b.attn.wk.bias.as_ref().map(|t| t.data().to_vec());

                let wv_mat = QuantizedMatrixQ4::from_f32(d, kv_dim, &b.attn.wv.weight.data());
                let wv_bias = b.attn.wv.bias.as_ref().map(|t| t.data().to_vec());

                let wo_mat = QuantizedMatrixQ4::from_f32(d, d, &b.attn.wo.weight.data());
                let wo_bias = b.attn.wo.bias.as_ref().map(|t| t.data().to_vec());

                let w_gate_mat = QuantizedMatrixQ4::from_f32(d, cfg.d_ff, &b.ffn.w1.weight.data());
                let w_up_mat = QuantizedMatrixQ4::from_f32(d, cfg.d_ff, &b.ffn.w3.weight.data());
                let w_down_mat = QuantizedMatrixQ4::from_f32(cfg.d_ff, d, &b.ffn.w2.weight.data());

                QuantizedBlockQ4 {
                    attn_norm,
                    wq: QuantizedLinearQ4::new(wq_mat, wq_bias),
                    wk: QuantizedLinearQ4::new(wk_mat, wk_bias),
                    wv: QuantizedLinearQ4::new(wv_mat, wv_bias),
                    wo: QuantizedLinearQ4::new(wo_mat, wo_bias),
                    ffn_norm,
                    w_gate: QuantizedLinearQ4::new(w_gate_mat, None),
                    w_up: QuantizedLinearQ4::new(w_up_mat, None),
                    w_down: QuantizedLinearQ4::new(w_down_mat, None),
                }
            })
            .collect();

        let norm = model.norm.gamma.data().to_vec();
        // В модели веса lm_head разделены с tok_emb [vocab_size, d].
        // Для matvec [d] * W = [vocab_size] матрица должна быть [d, vocab_size].
        let mut tok_emb_t = vec![0.0f32; d * cfg.vocab_size];
        for v in 0..cfg.vocab_size {
            for j in 0..d {
                tok_emb_t[j * cfg.vocab_size + v] = tok_emb[v * d + j];
            }
        }
        let lm_head = QuantizedMatrixQ4::from_f32(d, cfg.vocab_size, &tok_emb_t);
        let mut rope = Rope::new(dh, cfg.rope_base);
        rope.scaling = cfg.rope_scaling;

        QuantizedModel {
            cfg,
            tok_emb,
            blocks,
            norm,
            lm_head,
            rope,
        }
    }

    /// Загружает квантованную модель из файла `.tlm`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
        let model = Model::load(path)?;
        Ok(Self::from_model(&model))
    }

    /// Один шаг инференса для одного токена: вычисляет логиты следующего токена напрямую из 4 бит.
    pub fn forward_step(&self, tok: usize, cache: &mut KvCache, pos: usize, out_logits: &mut [f32]) {
        let d = self.cfg.d_model;
        let dh = self.cfg.head_dim();
        let h_q = self.cfg.n_heads;
        let h_kv = self.cfg.n_kv_heads;
        let groups = h_q / h_kv;
        let scale = 1.0 / (dh as f32).sqrt();

        // Буферы одного токена
        let mut x = vec![0.0f32; d];
        let emb_offset = tok * d;
        x.copy_from_slice(&self.tok_emb[emb_offset..emb_offset + d]);

        let mut norm_buf = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; h_kv * dh];
        let mut v = vec![0.0f32; h_kv * dh];
        let mut attn_out = vec![0.0f32; d];
        let mut ffn_gate = vec![0.0f32; self.cfg.d_ff];
        let mut ffn_up = vec![0.0f32; self.cfg.d_ff];
        let mut ffn_swiglu = vec![0.0f32; self.cfg.d_ff];
        let mut ffn_down = vec![0.0f32; d];

        for (l_idx, block) in self.blocks.iter().enumerate() {
            // 1. RMSNorm перед вниманием
            Self::rms_norm_inplace(&x, &block.attn_norm, self.cfg.norm_eps, &mut norm_buf);

            // 2. Wq, Wk, Wv через AVX2 Q4_0
            block.wq.matvec(&norm_buf, &mut q);
            block.wk.matvec(&norm_buf, &mut k);
            block.wv.matvec(&norm_buf, &mut v);

            // 3. RoPE поворот по позиции pos
            self.apply_rope_heads(&mut q, pos, h_q, dh);
            self.apply_rope_heads(&mut k, pos, h_kv, dh);

            // 4. Запись k и v в KV-кэш слоя
            cache.layers[l_idx].append(&k, &v, 1);
            let total_len = cache.layers[l_idx].len;

            // 5. Внимание по KV-кэшу (GQA: h_q запросов смотрят на h_kv ключей)
            let layer_k = &cache.layers[l_idx].k;
            let layer_v = &cache.layers[l_idx].v;

            for hq in 0..h_q {
                let hkv = hq / groups;
                let q_head = &q[hq * dh..(hq + 1) * dh];
                let k_head = &layer_k[hkv];
                let v_head = &layer_v[hkv];

                // Скалярные произведения с ключами 0..total_len
                let mut max_s = f32::NEG_INFINITY;
                let mut scores = Vec::with_capacity(total_len);
                for t in 0..total_len {
                    let k_t = &k_head[t * dh..(t + 1) * dh];
                    let s = q_head.iter().zip(k_t).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }

                // Softmax
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                for s in &mut scores {
                    *s /= sum_exp;
                }

                // Взвешенное суммирование V
                let out_head = &mut attn_out[hq * dh..(hq + 1) * dh];
                out_head.fill(0.0);
                for (t, &weight) in scores.iter().enumerate() {
                    let v_t = &v_head[t * dh..(t + 1) * dh];
                    for (o, &val) in out_head.iter_mut().zip(v_t) {
                        *o += weight * val;
                    }
                }
            }

            // 6. Выходная проекция Wo
            block.wo.matvec(&attn_out, &mut norm_buf);
            for i in 0..d {
                x[i] += norm_buf[i];
            }

            // 7. RMSNorm перед FFN
            Self::rms_norm_inplace(&x, &block.ffn_norm, self.cfg.norm_eps, &mut norm_buf);

            // 8. SwiGLU FFN через AVX2 Q4_0
            block.w_gate.matvec(&norm_buf, &mut ffn_gate);
            block.w_up.matvec(&norm_buf, &mut ffn_up);

            for i in 0..self.cfg.d_ff {
                let g = ffn_gate[i];
                let silu = g / (1.0 + (-g).exp());
                ffn_swiglu[i] = silu * ffn_up[i];
            }

            block.w_down.matvec(&ffn_swiglu, &mut ffn_down);
            for i in 0..d {
                x[i] += ffn_down[i];
            }
        }

        // Финальный RMSNorm
        Self::rms_norm_inplace(&x, &self.norm, self.cfg.norm_eps, &mut norm_buf);

        // Проекция в словарь через Q4_0 lm_head
        self.lm_head.matvec(&norm_buf, out_logits);
    }

    /// Генерация продолжения последовательности жадным выбором.
    pub fn generate(&self, prompt: &[usize], max_new: usize, stop: Option<usize>) -> Vec<usize> {
        let mut cache = KvCache::new(&self.cfg);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let mut out = Vec::new();

        // Префилл
        for (pos, &tok) in prompt.iter().enumerate() {
            self.forward_step(tok, &mut cache, pos, &mut logits);
        }

        let mut pos = prompt.len();
        for _ in 0..max_new {
            if pos >= self.cfg.max_seq_len {
                break;
            }
            // Жадный выбор argmax
            let next_tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            if Some(next_tok) == stop {
                break;
            }

            out.push(next_tok);
            self.forward_step(next_tok, &mut cache, pos, &mut logits);
            pos += 1;
        }

        out
    }

    #[inline]
    fn rms_norm_inplace(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len();
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / n as f32 + eps).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv_rms * gamma[i];
        }
    }

    pub fn set_rope_scaling(&mut self, scaling: Option<tl_nn::RopeScaling>) {
        self.rope.scaling = scaling;
    }

    #[inline]
    fn apply_rope_heads(&self, x: &mut [f32], pos: usize, n_heads: usize, _head_dim: usize) {
        self.rope.apply_to_slice(x, pos, n_heads);
    }
}

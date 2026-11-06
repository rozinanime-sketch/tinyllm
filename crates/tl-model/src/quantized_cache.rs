//! Квантованный в INT8 KV-кэш (KIVI / llama.cpp kv-cache-type).
//!
//! Сжимает векторы ключей (K) и значений (V) в 8-битные целые числа со скользящим масштабом
//! на каждую голову токена:
//! `K_f32 ≈ K_i8 * scale_k`
//! `V_f32 ≈ V_i8 * scale_v`
//!
//! Экономит до 3.8x оперативной памяти (68 байт вместо 256 байт на голову dh=64).

use crate::Config;

/// Квантованный слой KV-кэша для одного слоя трансформера.
#[derive(Clone, Debug)]
pub struct QuantizedLayerCache {
    pub heads: usize,
    pub head_dim: usize,
    /// Квантованные ключи: [heads, len * head_dim]
    pub k: Vec<Vec<i8>>,
    /// Масштабы ключей на каждый токен: [heads, len]
    pub k_scales: Vec<Vec<f32>>,
    /// Квантованные значения: [heads, len * head_dim]
    pub v: Vec<Vec<i8>>,
    /// Масштабы значений на каждый токен: [heads, len]
    pub v_scales: Vec<Vec<f32>>,
    pub len: usize,
}

impl QuantizedLayerCache {
    pub fn new(heads: usize, head_dim: usize) -> Self {
        Self {
            heads,
            head_dim,
            k: vec![Vec::new(); heads],
            k_scales: vec![Vec::new(); heads],
            v: vec![Vec::new(); heads],
            v_scales: vec![Vec::new(); heads],
            len: 0,
        }
    }

    /// Добавляет `t` токенов в кэш с динамическим INT8-квантованием.
    pub fn append(&mut self, k_in: &[f32], v_in: &[f32], t: usize) {
        let hd = self.head_dim;
        let block = t * hd;

        for h in 0..self.heads {
            let k_head = &k_in[h * block..(h + 1) * block];
            let v_head = &v_in[h * block..(h + 1) * block];

            for tok_idx in 0..t {
                let k_tok = &k_head[tok_idx * hd..(tok_idx + 1) * hd];
                let v_tok = &v_head[tok_idx * hd..(tok_idx + 1) * hd];

                let (k_q, k_sc) = Self::quantize_row(k_tok);
                let (v_q, v_sc) = Self::quantize_row(v_tok);

                self.k[h].extend_from_slice(&k_q);
                self.k_scales[h].push(k_sc);

                self.v[h].extend_from_slice(&v_q);
                self.v_scales[h].push(v_sc);
            }
        }
        self.len += t;
    }

    /// Быстрое вычисление скалярного произведения Q * K^T для головы `h` и токена `tok_idx`.
    #[inline]
    pub fn dot_k(&self, h: usize, tok_idx: usize, q: &[f32]) -> f32 {
        let hd = self.head_dim;
        let k_slice = &self.k[h][tok_idx * hd..(tok_idx + 1) * hd];
        let sc = self.k_scales[h][tok_idx];

        let mut dot = 0.0f32;
        for i in 0..hd {
            dot += q[i] * (k_slice[i] as f32);
        }
        dot * sc
    }

    /// Добавление взвешенного значения V в выходной буфер головы.
    #[inline]
    pub fn add_weighted_v(&self, h: usize, tok_idx: usize, weight: f32, out: &mut [f32]) {
        let hd = self.head_dim;
        let v_slice = &self.v[h][tok_idx * hd..(tok_idx + 1) * hd];
        let eff_weight = weight * self.v_scales[h][tok_idx];

        for i in 0..hd {
            out[i] += eff_weight * (v_slice[i] as f32);
        }
    }

    /// Откат кэша до заданной длины.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            let hd = self.head_dim;
            for h in 0..self.heads {
                self.k[h].truncate(new_len * hd);
                self.k_scales[h].truncate(new_len);
                self.v[h].truncate(new_len * hd);
                self.v_scales[h].truncate(new_len);
            }
            self.len = new_len;
        }
    }

    /// Квантование строки float32 в i8 + scale.
    #[inline]
    fn quantize_row(src: &[f32]) -> (Vec<i8>, f32) {
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }

        let scale = amax / 127.0;
        let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };

        let q: Vec<i8> = src
            .iter()
            .map(|&v| (v * inv_scale).round().clamp(-127.0, 127.0) as i8)
            .collect();

        (q, scale)
    }
}

/// Квантованный в INT8 KV-кэш для всей модели.
#[derive(Clone, Debug)]
pub struct QuantizedKvCache {
    pub layers: Vec<QuantizedLayerCache>,
}

impl QuantizedKvCache {
    pub fn new(cfg: &Config) -> Self {
        let n_kv = cfg.actual_n_kv_heads();
        Self {
            layers: (0..cfg.n_layers)
                .map(|_| QuantizedLayerCache::new(n_kv, cfg.head_dim()))
                .collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn truncate(&mut self, new_len: usize) {
        for l in &mut self.layers {
            l.truncate(new_len);
        }
    }

    /// Оценка объема потребляемой оперативной памяти (в байтах).
    pub fn memory_bytes(&self) -> usize {
        let mut bytes = 0;
        for l in &self.layers {
            for h in 0..l.heads {
                bytes += l.k[h].len() * std::mem::size_of::<i8>();
                bytes += l.k_scales[h].len() * std::mem::size_of::<f32>();
                bytes += l.v[h].len() * std::mem::size_of::<i8>();
                bytes += l.v_scales[h].len() * std::mem::size_of::<f32>();
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantized_kv_cache_accuracy_and_compression() {
        let heads = 2;
        let head_dim = 64;
        let mut q_layer = QuantizedLayerCache::new(heads, head_dim);

        // Создаем тестовые данные K и V
        let k_orig: Vec<f32> = (0..heads * head_dim).map(|i| (i as f32 * 0.1).sin()).collect();
        let v_orig: Vec<f32> = (0..heads * head_dim).map(|i| (i as f32 * 0.1).cos()).collect();

        q_layer.append(&k_orig, &v_orig, 1);
        assert_eq!(q_layer.len, 1);

        // Тестируем dot product с вектором Q
        let q_vec: Vec<f32> = (0..head_dim).map(|i| (i as f32 * 0.2).cos()).collect();

        // Эталонный FP32 dot product
        let expected_dot: f32 = q_vec
            .iter()
            .zip(&k_orig[..head_dim])
            .map(|(&a, &b)| a * b)
            .sum();

        // Квантованный INT8 dot product
        let quant_dot = q_layer.dot_k(0, 0, &q_vec);

        let diff = (expected_dot - quant_dot).abs();
        let rel_err = diff / (expected_dot.abs() + 1e-5);
        assert!(
            rel_err < 0.02 || diff < 0.05,
            "expected {expected_dot}, got {quant_dot}, rel_err: {rel_err}"
        );

        // Проверяем взвешенную сумму V
        let mut expected_v_out = vec![0.0f32; head_dim];
        for i in 0..head_dim {
            expected_v_out[i] += 0.75 * v_orig[i];
        }

        let mut quant_v_out = vec![0.0f32; head_dim];
        q_layer.add_weighted_v(0, 0, 0.75, &mut quant_v_out);

        for i in 0..head_dim {
            let v_diff = (expected_v_out[i] - quant_v_out[i]).abs();
            assert!(v_diff < 0.05, "V mismatch at {i}: expected {}, got {}", expected_v_out[i], quant_v_out[i]);
        }
    }
}

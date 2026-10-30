//! Блочное квантование весов Q8_0 и Q4_0 для компактного хранения и ускоренного инференса.
//! Каждые 32 значения f32 квантуются в один масштабный множитель d (f32) и целые числа (i8 или 4-битные полубайты).
//!
//! Q8_0: 36 байт на блок 32 чисел (~3.55x сжатие).
//! Q4_0: 20 байт на блок 32 чисел (~6.4x сжатие, 1B модель занимает всего ~640 МБ!).

/// Размер блока квантования Q8_0 и Q4_0.
pub const Q8_BLOCK_SIZE: usize = 32;
pub const Q4_BLOCK_SIZE: usize = 32;

/// Блок из 32 квантованных значений (Q4_0).
/// Размер в памяти: 4 байта (d: f32) + 16 байт (32 × 4 бита) = 20 байт.
/// Сжатие: 6.4x по сравнению с FP32 (128 байт).
/// Порядок: qs[j] & 0x0F — значение j (0..16), qs[j] >> 4 — значение j+16 (16..32).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ4 {
    pub d: f32,
    pub qs: [u8; 16],
}

impl Default for BlockQ4 {
    fn default() -> Self {
        BlockQ4 {
            d: 0.0,
            qs: [0; 16],
        }
    }
}

/// Квантует срез `f32` в блоки `BlockQ4` (Q4_0).
/// Длина `src` должна быть кратна 32.
pub fn quantize_q4(src: &[f32], dst: &mut [BlockQ4]) {
    assert!(src.len().is_multiple_of(Q4_BLOCK_SIZE), "src len must be multiple of 32");
    assert_eq!(src.len() / Q4_BLOCK_SIZE, dst.len(), "dst len mismatch");

    for (chunk, block) in src.as_chunks::<Q4_BLOCK_SIZE>().0.iter().zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 7.0;
        let id = if d != 0.0 { 7.0 / amax } else { 0.0 };
        block.d = d;
        for j in 0..16 {
            let q0 = (chunk[j] * id).round().clamp(-8.0, 7.0) as i8;
            let q1 = (chunk[j + 16] * id).round().clamp(-8.0, 7.0) as i8;
            let u0 = (q0 + 8) as u8;
            let u1 = (q1 + 8) as u8;
            block.qs[j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
        }
    }
}

/// Восстанавливает `f32` значения из квантованных блоков `BlockQ4` (Q4_0).
pub fn dequantize_q4(src: &[BlockQ4], dst: &mut [f32]) {
    assert_eq!(src.len() * Q4_BLOCK_SIZE, dst.len(), "dst len mismatch");

    for (block, chunk) in src.iter().zip(dst.as_chunks_mut::<Q4_BLOCK_SIZE>().0.iter_mut()) {
        let d = block.d;
        for j in 0..16 {
            let byte = block.qs[j];
            let q0 = (byte & 0x0F) as i8 - 8;
            let q1 = (byte >> 4) as i8 - 8;
            chunk[j] = q0 as f32 * d;
            chunk[j + 16] = q1 as f32 * d;
        }
    }
}

/// Быстрое скалярное произведение непрерывного блока квантованных весов Q4_0 на вектор `x`.
/// Автоматически использует AVX2 + FMA при наличии поддержки процессором.
#[inline]
pub fn vec_dot_q4(blocks: &[BlockQ4], x: &[f32]) -> f32 {
    debug_assert_eq!(blocks.len() * Q4_BLOCK_SIZE, x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q4_avx2(blocks, x) };
        }
    }
    vec_dot_q4_scalar(blocks, x)
}

/// Базовая скалярная реализация скалярного произведения Q4_0.
pub fn vec_dot_q4_scalar(blocks: &[BlockQ4], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, x_chunk) in blocks.iter().zip(x.as_chunks::<Q4_BLOCK_SIZE>().0.iter()) {
        let mut b_sum = 0.0f32;
        for j in 0..16 {
            let byte = b.qs[j];
            let q0 = (byte & 0x0F) as i8 - 8;
            let q1 = (byte >> 4) as i8 - 8;
            b_sum += (q0 as f32) * x_chunk[j] + (q1 as f32) * x_chunk[j + 16];
        }
        sum += b.d * b_sum;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_avx2(blocks: &[BlockQ4], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut total_acc = _mm256_setzero_ps();
    let mut x_ptr = x.as_ptr();
    let mask_low = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);

    for b in blocks {
        let d_vec = _mm256_set1_ps(b.d);
        let qs_raw = _mm_loadu_si128(b.qs.as_ptr() as *const __m128i);

        // Младшие полубайты (элементы 0..16)
        let low_u = _mm_and_si128(qs_raw, mask_low);
        let low_s = _mm_sub_epi8(low_u, eight);

        // Старшие полубайты (элементы 16..32)
        let high_u = _mm_and_si128(_mm_srli_epi16(qs_raw, 4), mask_low);
        let high_s = _mm_sub_epi8(high_u, eight);

        // low_s[0..8]
        let q0_8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_s));
        let x0_ps = _mm256_loadu_ps(x_ptr);
        let mut block_acc = _mm256_mul_ps(q0_8, x0_ps);

        // low_s[8..16]
        let low_s_hi = _mm_srli_si128(low_s, 8);
        let q1_8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_s_hi));
        let x1_ps = _mm256_loadu_ps(x_ptr.add(8));
        block_acc = _mm256_fmadd_ps(q1_8, x1_ps, block_acc);

        // high_s[0..8] (элементы 16..24)
        let q2_8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_s));
        let x2_ps = _mm256_loadu_ps(x_ptr.add(16));
        block_acc = _mm256_fmadd_ps(q2_8, x2_ps, block_acc);

        // high_s[8..16] (элементы 24..32)
        let high_s_hi = _mm_srli_si128(high_s, 8);
        let q3_8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_s_hi));
        let x3_ps = _mm256_loadu_ps(x_ptr.add(24));
        block_acc = _mm256_fmadd_ps(q3_8, x3_ps, block_acc);

        // Накопление вклада блока
        total_acc = _mm256_fmadd_ps(block_acc, d_vec, total_acc);

        x_ptr = x_ptr.add(Q4_BLOCK_SIZE);
    }

    // Горизонтальная сумма элементов total_acc
    let vlow = _mm256_castps256_ps128(total_acc);
    let vhigh = _mm256_extractf128_ps(total_acc, 1);
    let v128 = _mm_add_ps(vlow, vhigh);
    let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
    let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
    _mm_cvtss_f32(v32)
}

/// Квантованная матрица весов в формате Q4_0, оптимизированная для векторного умножения y = x * W.
/// Веса сохраняются по колонкам исходной матрицы [in_features, out_features].
/// Сжатие: 6.4x.
#[derive(Clone, Debug)]
pub struct QuantizedMatrixQ4 {
    pub in_features: usize,
    pub out_features: usize,
    /// Блоки колонок, идущие подряд: [out_features, in_features / 32]
    pub blocks: Vec<BlockQ4>,
}

impl QuantizedMatrixQ4 {
    /// Создает квантованную матрицу Q4_0 из плоских весов [in_features, out_features].
    pub fn from_f32(in_features: usize, out_features: usize, weights: &[f32]) -> Self {
        assert_eq!(in_features * out_features, weights.len());
        assert!(in_features.is_multiple_of(Q4_BLOCK_SIZE), "in_features must be multiple of 32");

        let blocks_per_col = in_features / Q4_BLOCK_SIZE;
        let mut blocks = vec![BlockQ4::default(); out_features * blocks_per_col];

        let mut col_buf = vec![0.0f32; in_features];
        for c in 0..out_features {
            for r in 0..in_features {
                col_buf[r] = weights[r * out_features + c];
            }
            let dst = &mut blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            quantize_q4(&col_buf, dst);
        }

        QuantizedMatrixQ4 {
            in_features,
            out_features,
            blocks,
        }
    }

    /// Восстанавливает веса в исходный формат [in_features, out_features].
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.in_features * self.out_features];
        let blocks_per_col = self.in_features / Q4_BLOCK_SIZE;
        let mut col_buf = vec![0.0f32; self.in_features];

        for c in 0..self.out_features {
            let src = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            dequantize_q4(src, &mut col_buf);
            for r in 0..self.in_features {
                out[r * self.out_features + c] = col_buf[r];
            }
        }
        out
    }

    /// Быстрое умножение матрицы на вектор: out [out_features] = x [in_features] * W.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.in_features, x.len());
        assert_eq!(self.out_features, out.len());

        let blocks_per_col = self.in_features / Q4_BLOCK_SIZE;
        let work = self.in_features * self.out_features;
        let threads = crate::gemm::num_threads()
            .min(self.out_features)
            .min((work / 65536).max(1));

        if threads <= 1 {
            for (c, out_val) in out.iter_mut().enumerate() {
                let col_blocks = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                *out_val = vec_dot_q4(col_blocks, x);
            }
        } else {
            let per = self.out_features.div_ceil(threads);
            let blocks = &self.blocks;
            std::thread::scope(|s| {
                for (t, chunk) in out.chunks_mut(per).enumerate() {
                    let start_c = t * per;
                    s.spawn(move || {
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let c = start_c + i;
                            let col_blocks = &blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                            *out_val = vec_dot_q4(col_blocks, x);
                        }
                    });
                }
            });
        }
    }
}

/// Блок из 32 квантованных значений (Q8_0).
/// Размер в памяти: 4 байта (f32) + 32 байта (32 × i8) = 36 байт (вместо 128 байт для 32 × f32).
/// Сжатие: ~3.55x.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8 {
    pub d: f32,
    pub qs: [i8; Q8_BLOCK_SIZE],
}

impl Default for BlockQ8 {
    fn default() -> Self {
        BlockQ8 {
            d: 0.0,
            qs: [0; Q8_BLOCK_SIZE],
        }
    }
}

/// Квантует срез `f32` в блоки `BlockQ8`.
/// Длина `src` должна быть кратна 32.
pub fn quantize_q8(src: &[f32], dst: &mut [BlockQ8]) {
    assert!(src.len().is_multiple_of(Q8_BLOCK_SIZE), "src len must be multiple of 32");
    assert_eq!(src.len() / Q8_BLOCK_SIZE, dst.len(), "dst len mismatch");

    for (chunk, block) in src.as_chunks::<Q8_BLOCK_SIZE>().0.iter().zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 127.0 / amax } else { 0.0 };
        block.d = d;
        for (q_out, &val) in block.qs.iter_mut().zip(chunk.iter()) {
            let q = (val * id).round();
            *q_out = q.clamp(-128.0, 127.0) as i8;
        }
    }
}

/// Восстанавливает `f32` значения из квантованных блоков `BlockQ8`.
pub fn dequantize_q8(src: &[BlockQ8], dst: &mut [f32]) {
    assert_eq!(src.len() * Q8_BLOCK_SIZE, dst.len(), "dst len mismatch");

    for (block, chunk) in src.iter().zip(dst.as_chunks_mut::<Q8_BLOCK_SIZE>().0.iter_mut()) {
        let d = block.d;
        for (out, &q) in chunk.iter_mut().zip(block.qs.iter()) {
            *out = q as f32 * d;
        }
    }
}

/// Быстрое скалярное произведение непрерывного блока квантованных весов на вектор `x`.
/// Автоматически использует AVX2 + FMA при наличии поддержки процессором.
#[inline]
pub fn vec_dot_q8(blocks: &[BlockQ8], x: &[f32]) -> f32 {
    debug_assert_eq!(blocks.len() * Q8_BLOCK_SIZE, x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q8_avx2(blocks, x) };
        }
    }
    vec_dot_q8_scalar(blocks, x)
}

/// Базовая скалярная реализация скалярного произведения Q8.
pub fn vec_dot_q8_scalar(blocks: &[BlockQ8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, x_chunk) in blocks.iter().zip(x.as_chunks::<Q8_BLOCK_SIZE>().0.iter()) {
        let mut b_sum = 0.0f32;
        for (&q, &xv) in b.qs.iter().zip(x_chunk.iter()) {
            b_sum += (q as f32) * xv;
        }
        sum += b.d * b_sum;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q8_avx2(blocks: &[BlockQ8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut total_acc = _mm256_setzero_ps();
    let mut x_ptr = x.as_ptr();

    for b in blocks {
        let d_vec = _mm256_set1_ps(b.d);
        let qs_ptr = b.qs.as_ptr();

        // 0..8
        let q0_i64 = (qs_ptr as *const i64).read_unaligned();
        let q0_8 = _mm_cvtsi64_si128(q0_i64);
        let q0_32 = _mm256_cvtepi8_epi32(q0_8);
        let q0_ps = _mm256_cvtepi32_ps(q0_32);
        let x0_ps = _mm256_loadu_ps(x_ptr);
        let mut block_acc = _mm256_mul_ps(q0_ps, x0_ps);

        // 8..16
        let q1_i64 = (qs_ptr.add(8) as *const i64).read_unaligned();
        let q1_8 = _mm_cvtsi64_si128(q1_i64);
        let q1_32 = _mm256_cvtepi8_epi32(q1_8);
        let q1_ps = _mm256_cvtepi32_ps(q1_32);
        let x1_ps = _mm256_loadu_ps(x_ptr.add(8));
        block_acc = _mm256_fmadd_ps(q1_ps, x1_ps, block_acc);

        // 16..24
        let q2_i64 = (qs_ptr.add(16) as *const i64).read_unaligned();
        let q2_8 = _mm_cvtsi64_si128(q2_i64);
        let q2_32 = _mm256_cvtepi8_epi32(q2_8);
        let q2_ps = _mm256_cvtepi32_ps(q2_32);
        let x2_ps = _mm256_loadu_ps(x_ptr.add(16));
        block_acc = _mm256_fmadd_ps(q2_ps, x2_ps, block_acc);

        // 24..32
        let q3_i64 = (qs_ptr.add(24) as *const i64).read_unaligned();
        let q3_8 = _mm_cvtsi64_si128(q3_i64);
        let q3_32 = _mm256_cvtepi8_epi32(q3_8);
        let q3_ps = _mm256_cvtepi32_ps(q3_32);
        let x3_ps = _mm256_loadu_ps(x_ptr.add(24));
        block_acc = _mm256_fmadd_ps(q3_ps, x3_ps, block_acc);

        // Накопление вклада блока
        total_acc = _mm256_fmadd_ps(block_acc, d_vec, total_acc);

        x_ptr = x_ptr.add(Q8_BLOCK_SIZE);
    }

    // Горизонтальная сумма элементов total_acc
    let vlow = _mm256_castps256_ps128(total_acc);
    let vhigh = _mm256_extractf128_ps(total_acc, 1);
    let v128 = _mm_add_ps(vlow, vhigh);
    let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
    let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
    _mm_cvtss_f32(v32)
}

/// Квантованная матрица весов в формате Q8_0, оптимизированная для векторного умножения y = x * W.
/// Веса сохраняются по колонкам исходной матрицы [in_features, out_features],
/// благодаря чему умножение на входной вектор x [in_features] выполняется как параллельное
/// скалярное произведение x на непрерывные блоки каждой колонки.
#[derive(Clone, Debug)]
pub struct QuantizedMatrixQ8 {
    pub in_features: usize,
    pub out_features: usize,
    /// Блоки колонок, идущие подряд: [out_features, in_features / 32]
    pub blocks: Vec<BlockQ8>,
}

impl QuantizedMatrixQ8 {
    /// Создает квантованную матрицу из плоских весов [in_features, out_features].
    pub fn from_f32(in_features: usize, out_features: usize, weights: &[f32]) -> Self {
        assert_eq!(in_features * out_features, weights.len());
        assert!(in_features.is_multiple_of(Q8_BLOCK_SIZE), "in_features must be multiple of 32");

        let blocks_per_col = in_features / Q8_BLOCK_SIZE;
        let mut blocks = vec![BlockQ8::default(); out_features * blocks_per_col];

        // Извлекаем колонки и квантуем их в непрерывные блоки
        let mut col_buf = vec![0.0f32; in_features];
        for c in 0..out_features {
            for r in 0..in_features {
                col_buf[r] = weights[r * out_features + c];
            }
            let dst = &mut blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            quantize_q8(&col_buf, dst);
        }

        QuantizedMatrixQ8 {
            in_features,
            out_features,
            blocks,
        }
    }

    /// Восстанавливает веса в исходный формат [in_features, out_features].
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.in_features * self.out_features];
        let blocks_per_col = self.in_features / Q8_BLOCK_SIZE;
        let mut col_buf = vec![0.0f32; self.in_features];

        for c in 0..self.out_features {
            let src = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            dequantize_q8(src, &mut col_buf);
            for r in 0..self.in_features {
                out[r * self.out_features + c] = col_buf[r];
            }
        }
        out
    }

    /// Быстрое умножение матрицы на вектор: out [out_features] = x [in_features] * W.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.in_features, x.len());
        assert_eq!(self.out_features, out.len());

        let blocks_per_col = self.in_features / Q8_BLOCK_SIZE;
        let work = self.in_features * self.out_features;
        let threads = crate::gemm::num_threads()
            .min(self.out_features)
            .min((work / 65536).max(1));

        if threads <= 1 {
            for (c, out_val) in out.iter_mut().enumerate() {
                let col_blocks = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                *out_val = vec_dot_q8(col_blocks, x);
            }
        } else {
            let per = self.out_features.div_ceil(threads);
            let blocks = &self.blocks;
            std::thread::scope(|s| {
                for (t, chunk) in out.chunks_mut(per).enumerate() {
                    let start_c = t * per;
                    s.spawn(move || {
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let c = start_c + i;
                            let col_blocks = &blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                            *out_val = vec_dot_q8(col_blocks, x);
                        }
                    });
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_and_dequantize_roundtrip() {
        let mut src = vec![0.0f32; 64];
        for i in 0..64 {
            src[i] = ((i as f32) - 32.0) * 0.125;
        }

        let mut blocks = vec![BlockQ8::default(); 2];
        quantize_q8(&src, &mut blocks);

        let mut reconstructed = vec![0.0f32; 64];
        dequantize_q8(&blocks, &mut reconstructed);

        for (a, b) in src.iter().zip(reconstructed.iter()) {
            assert!((a - b).abs() < 0.05, "expected ~{a}, got {b}");
        }
    }

    #[test]
    fn quantized_matrix_matvec_matches_f32() {
        let in_dim = 64;
        let out_dim = 32;

        let mut weights = vec![0.0f32; in_dim * out_dim];
        for i in 0..weights.len() {
            weights[i] = ((i % 17) as f32 - 8.0) * 0.05;
        }

        let qmat = QuantizedMatrixQ8::from_f32(in_dim, out_dim, &weights);
        let mut x = vec![0.0f32; in_dim];
        for i in 0..in_dim {
            x[i] = ((i % 7) as f32 - 3.0) * 0.2;
        }

        // 1. Опорный расчет в f32
        let mut expected = vec![0.0f32; out_dim];
        for c in 0..out_dim {
            let mut sum = 0.0f32;
            for r in 0..in_dim {
                sum += x[r] * weights[r * out_dim + c];
            }
            expected[c] = sum;
        }

        // 2. Квантованный matvec
        let mut got = vec![0.0f32; out_dim];
        qmat.matvec(&x, &mut got);

        for c in 0..out_dim {
            let diff = (expected[c] - got[c]).abs();
            let rel = diff / (expected[c].abs() + 1e-5);
            assert!(
                diff < 0.1 || rel < 0.05,
                "out[{c}] expected {}, got {}, diff {diff}",
                expected[c],
                got[c]
            );
        }
    }

    #[test]
    fn vec_dot_q8_matches_scalar() {
        let n = 256;
        let mut x = vec![0.0f32; n];
        let mut w = vec![0.0f32; n];
        for i in 0..n {
            x[i] = ((i as f32) * 0.17).sin();
            w[i] = ((i as f32) * 0.31).cos() * 2.5;
        }

        let mut blocks = vec![BlockQ8::default(); n / Q8_BLOCK_SIZE];
        quantize_q8(&w, &mut blocks);

        let scalar = vec_dot_q8_scalar(&blocks, &x);
        let fast = vec_dot_q8(&blocks, &x);

        assert!(
            (scalar - fast).abs() < 1e-4,
            "scalar {scalar} vs fast {fast} differ by {}",
            (scalar - fast).abs()
        );
    }

    #[test]
    fn quantize_and_dequantize_roundtrip_q4() {
        let mut src = vec![0.0f32; 64];
        for i in 0..64 {
            src[i] = ((i as f32) - 32.0) * 0.125;
        }

        let mut blocks = vec![BlockQ4::default(); 2];
        quantize_q4(&src, &mut blocks);

        let mut reconstructed = vec![0.0f32; 64];
        dequantize_q4(&blocks, &mut reconstructed);

        for (a, b) in src.iter().zip(reconstructed.iter()) {
            assert!((a - b).abs() < 0.35, "expected ~{a}, got {b}");
        }
    }

    #[test]
    fn vec_dot_q4_matches_scalar() {
        let n = 256;
        let mut x = vec![0.0f32; n];
        let mut w = vec![0.0f32; n];
        for i in 0..n {
            x[i] = ((i as f32) * 0.17).sin();
            w[i] = ((i as f32) * 0.31).cos() * 2.5;
        }

        let mut blocks = vec![BlockQ4::default(); n / Q4_BLOCK_SIZE];
        quantize_q4(&w, &mut blocks);

        let scalar = vec_dot_q4_scalar(&blocks, &x);
        let fast = vec_dot_q4(&blocks, &x);

        assert!(
            (scalar - fast).abs() < 1e-3,
            "scalar {scalar} vs fast {fast} differ by {}",
            (scalar - fast).abs()
        );
    }

    #[test]
    fn quantized_matrix_matvec_matches_f32_q4() {
        let in_dim = 64;
        let out_dim = 32;

        let mut weights = vec![0.0f32; in_dim * out_dim];
        for i in 0..weights.len() {
            weights[i] = ((i % 17) as f32 - 8.0) * 0.05;
        }

        let qmat = QuantizedMatrixQ4::from_f32(in_dim, out_dim, &weights);
        let mut x = vec![0.0f32; in_dim];
        for i in 0..in_dim {
            x[i] = ((i % 7) as f32 - 3.0) * 0.2;
        }

        let mut expected = vec![0.0f32; out_dim];
        for c in 0..out_dim {
            let mut sum = 0.0f32;
            for r in 0..in_dim {
                sum += x[r] * weights[r * out_dim + c];
            }
            expected[c] = sum;
        }

        let mut got = vec![0.0f32; out_dim];
        qmat.matvec(&x, &mut got);

        for c in 0..out_dim {
            let diff = (expected[c] - got[c]).abs();
            let rel = diff / (expected[c].abs() + 1e-5);
            assert!(
                diff < 0.25 || rel < 0.15,
                "out[{c}] expected {}, got {}, diff {diff}",
                expected[c],
                got[c]
            );
        }
    }
}

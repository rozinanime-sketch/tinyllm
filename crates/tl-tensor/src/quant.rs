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

/// Параллельное скалярное произведение двух рядов Q4_0 на общий вектор x (2-row register blocking).
/// Загружает элементы вектора x в YMM-регистры процессора один раз для обоих рядов,
/// сокращая трафик к L1/L2 кэшу памяти в 2 раза и повышая утилизацию FMA портов CPU.
pub fn vec_dot_q4_2row(blocks0: &[BlockQ4], blocks1: &[BlockQ4], x: &[f32]) -> (f32, f32) {
    debug_assert_eq!(blocks0.len(), blocks1.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q4_2row_avx2(blocks0, blocks1, x) };
        }
    }
    (vec_dot_q4_scalar(blocks0, x), vec_dot_q4_scalar(blocks1, x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_2row_avx2(blocks0: &[BlockQ4], blocks1: &[BlockQ4], x: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mut total_acc0 = _mm256_setzero_ps();
    let mut total_acc1 = _mm256_setzero_ps();
    let mut x_ptr = x.as_ptr();
    let mask_low = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);

    for (b0, b1) in blocks0.iter().zip(blocks1) {
        let d_vec0 = _mm256_set1_ps(b0.d);
        let d_vec1 = _mm256_set1_ps(b1.d);

        let x0_ps = _mm256_loadu_ps(x_ptr);
        let x1_ps = _mm256_loadu_ps(x_ptr.add(8));
        let x2_ps = _mm256_loadu_ps(x_ptr.add(16));
        let x3_ps = _mm256_loadu_ps(x_ptr.add(24));

        // --- Ряд 0 ---
        let qs_raw0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
        let low_u0 = _mm_and_si128(qs_raw0, mask_low);
        let low_s0 = _mm_sub_epi8(low_u0, eight);
        let high_u0 = _mm_and_si128(_mm_srli_epi16(qs_raw0, 4), mask_low);
        let high_s0 = _mm_sub_epi8(high_u0, eight);

        let q0_8_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_s0));
        let mut block_acc0 = _mm256_mul_ps(q0_8_0, x0_ps);
        let low_s_hi0 = _mm_srli_si128(low_s0, 8);
        let q1_8_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_s_hi0));
        block_acc0 = _mm256_fmadd_ps(q1_8_0, x1_ps, block_acc0);
        let q2_8_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_s0));
        block_acc0 = _mm256_fmadd_ps(q2_8_0, x2_ps, block_acc0);
        let high_s_hi0 = _mm_srli_si128(high_s0, 8);
        let q3_8_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_s_hi0));
        block_acc0 = _mm256_fmadd_ps(q3_8_0, x3_ps, block_acc0);
        total_acc0 = _mm256_fmadd_ps(block_acc0, d_vec0, total_acc0);

        // --- Ряд 1 ---
        let qs_raw1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
        let low_u1 = _mm_and_si128(qs_raw1, mask_low);
        let low_s1 = _mm_sub_epi8(low_u1, eight);
        let high_u1 = _mm_and_si128(_mm_srli_epi16(qs_raw1, 4), mask_low);
        let high_s1 = _mm_sub_epi8(high_u1, eight);

        let q0_8_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_s1));
        let mut block_acc1 = _mm256_mul_ps(q0_8_1, x0_ps);
        let low_s_hi1 = _mm_srli_si128(low_s1, 8);
        let q1_8_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_s_hi1));
        block_acc1 = _mm256_fmadd_ps(q1_8_1, x1_ps, block_acc1);
        let q2_8_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_s1));
        block_acc1 = _mm256_fmadd_ps(q2_8_1, x2_ps, block_acc1);
        let high_s_hi1 = _mm_srli_si128(high_s1, 8);
        let q3_8_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_s_hi1));
        block_acc1 = _mm256_fmadd_ps(q3_8_1, x3_ps, block_acc1);
        total_acc1 = _mm256_fmadd_ps(block_acc1, d_vec1, total_acc1);

        x_ptr = x_ptr.add(Q4_BLOCK_SIZE);
    }

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let vlow = _mm256_castps256_ps128(v);
        let vhigh = _mm256_extractf128_ps(v, 1);
        let v128 = _mm_add_ps(vlow, vhigh);
        let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
        _mm_cvtss_f32(v32)
    }

    (hsum256(total_acc0), hsum256(total_acc1))
}

/// Высокоскоростное целочисленное скалярное произведение W4A8 (веса Q4_0 на активации Q8_0).
/// Использует AVX2 инструкцию `_mm256_maddubs_epi16`, ускоряя вычисления на CPU.
#[inline]
pub fn vec_dot_q4_q8(blocks_q4: &[BlockQ4], blocks_q8: &[BlockQ8]) -> f32 {
    debug_assert_eq!(blocks_q4.len(), blocks_q8.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q4_q8_avx2(blocks_q4, blocks_q8) };
        }
    }
    vec_dot_q4_q8_scalar(blocks_q4, blocks_q8)
}

pub fn vec_dot_q4_q8_scalar(blocks_q4: &[BlockQ4], blocks_q8: &[BlockQ8]) -> f32 {
    let mut total = 0.0f32;
    for (b4, b8) in blocks_q4.iter().zip(blocks_q8.iter()) {
        let mut sum_i = 0i32;
        for j in 0..16 {
            let byte = b4.qs[j];
            let q0 = (byte & 0x0F) as i32 - 8;
            let q1 = (byte >> 4) as i32 - 8;
            sum_i += q0 * (b8.qs[j] as i32) + q1 * (b8.qs[j + 16] as i32);
        }
        total += (b4.d * b8.d) * (sum_i as f32);
    }
    total
}

/// Вычисляет скалярное произведение Q4_0 и Q8_0 блоков с использованием AVX2/FMA.
///
/// # Safety
///
/// Вызывающий код должен гарантировать, что целевой процессор поддерживает наборы инструкций AVX2 и FMA,
/// а также что длины `blocks_q4` и `blocks_q8` равны.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q4_q8_avx2(blocks_q4: &[BlockQ4], blocks_q8: &[BlockQ8]) -> f32 {
    use std::arch::x86_64::*;

    #[inline]
    unsafe fn hsum_ps256(v: __m256) -> f32 {
        let vlow = _mm256_castps256_ps128(v);
        let vhigh = _mm256_extractf128_ps(v, 1);
        let v128 = _mm_add_ps(vlow, vhigh);
        let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
        _mm_cvtss_f32(v32)
    }

    let mask_low = _mm_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);

    let mut total_acc = _mm256_setzero_ps();

    for (b4, b8) in blocks_q4.iter().zip(blocks_q8.iter()) {
        let raw128 = _mm_loadu_si128(b4.qs.as_ptr() as *const __m128i);
        let low_u8 = _mm_and_si128(raw128, mask_low);
        let high_u8 = _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low);
        let w_u8 = _mm256_set_m128i(high_u8, low_u8);

        let a_i8 = _mm256_loadu_si256(b8.qs.as_ptr() as *const __m256i);

        let prod_i16 = _mm256_maddubs_epi16(w_u8, a_i8);
        let sum_i32 = _mm256_madd_epi16(prod_i16, ones_i16);

        let sum_a_i16 = _mm256_maddubs_epi16(ones_u8, a_i8);
        let sum_a_i32 = _mm256_madd_epi16(sum_a_i16, ones_i16);

        let diff_i32 = _mm256_sub_epi32(sum_i32, _mm256_slli_epi32(sum_a_i32, 3));
        let sum_f32 = _mm256_cvtepi32_ps(diff_i32);

        let d = _mm256_set1_ps(b4.d * b8.d);
        total_acc = _mm256_fmadd_ps(sum_f32, d, total_acc);
    }

    hsum_ps256(total_acc)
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
            let mut c = 0;
            while c + 1 < self.out_features {
                let b0 = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                let b1 = &self.blocks[(c + 1) * blocks_per_col..(c + 2) * blocks_per_col];
                let (v0, v1) = vec_dot_q4_2row(b0, b1, x);
                out[c] = v0;
                out[c + 1] = v1;
                c += 2;
            }
            if c < self.out_features {
                let b0 = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                out[c] = vec_dot_q4(b0, x);
            }
        } else {
            let blocks = &self.blocks;
            let out_ptr = out.as_mut_ptr() as usize;
            crate::pool::ThreadPool::global().par_for(self.out_features, |start, end| {
                let out_slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start) };
                let mut i = 0;
                let len = end - start;
                while i + 1 < len {
                    let c0 = start + i;
                    let c1 = c0 + 1;
                    let b0 = &blocks[c0 * blocks_per_col..(c0 + 1) * blocks_per_col];
                    let b1 = &blocks[c1 * blocks_per_col..(c1 + 1) * blocks_per_col];
                    let (v0, v1) = vec_dot_q4_2row(b0, b1, x);
                    out_slice[i] = v0;
                    out_slice[i + 1] = v1;
                    i += 2;
                }
                if i < len {
                    let c0 = start + i;
                    let b0 = &blocks[c0 * blocks_per_col..(c0 + 1) * blocks_per_col];
                    out_slice[i] = vec_dot_q4(b0, x);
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

/// Параллельное скалярное произведение двух рядов Q8_0 на общий вектор x (2-row register blocking).
/// Загружает элементы вектора x в YMM-регистры один раз для обоих рядов,
/// исключая повторные обращения к памяти и повышая утилизацию FMA портов CPU.
pub fn vec_dot_q8_2row(blocks0: &[BlockQ8], blocks1: &[BlockQ8], x: &[f32]) -> (f32, f32) {
    debug_assert_eq!(blocks0.len(), blocks1.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q8_2row_avx2(blocks0, blocks1, x) };
        }
    }
    (vec_dot_q8_scalar(blocks0, x), vec_dot_q8_scalar(blocks1, x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q8_2row_avx2(blocks0: &[BlockQ8], blocks1: &[BlockQ8], x: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mut total_acc0 = _mm256_setzero_ps();
    let mut total_acc1 = _mm256_setzero_ps();
    let mut x_ptr = x.as_ptr();

    for (b0, b1) in blocks0.iter().zip(blocks1) {
        let d_vec0 = _mm256_set1_ps(b0.d);
        let d_vec1 = _mm256_set1_ps(b1.d);
        let qs_ptr0 = b0.qs.as_ptr();
        let qs_ptr1 = b1.qs.as_ptr();

        let x0_ps = _mm256_loadu_ps(x_ptr);
        let x1_ps = _mm256_loadu_ps(x_ptr.add(8));
        let x2_ps = _mm256_loadu_ps(x_ptr.add(16));
        let x3_ps = _mm256_loadu_ps(x_ptr.add(24));

        // --- Ряд 0 ---
        let q0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr0 as *const i64).read_unaligned())));
        let mut block_acc0 = _mm256_mul_ps(q0_0, x0_ps);
        let q1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr0.add(8) as *const i64).read_unaligned())));
        block_acc0 = _mm256_fmadd_ps(q1_0, x1_ps, block_acc0);
        let q2_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr0.add(16) as *const i64).read_unaligned())));
        block_acc0 = _mm256_fmadd_ps(q2_0, x2_ps, block_acc0);
        let q3_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr0.add(24) as *const i64).read_unaligned())));
        block_acc0 = _mm256_fmadd_ps(q3_0, x3_ps, block_acc0);
        total_acc0 = _mm256_fmadd_ps(block_acc0, d_vec0, total_acc0);

        // --- Ряд 1 ---
        let q0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr1 as *const i64).read_unaligned())));
        let mut block_acc1 = _mm256_mul_ps(q0_1, x0_ps);
        let q1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr1.add(8) as *const i64).read_unaligned())));
        block_acc1 = _mm256_fmadd_ps(q1_1, x1_ps, block_acc1);
        let q2_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr1.add(16) as *const i64).read_unaligned())));
        block_acc1 = _mm256_fmadd_ps(q2_1, x2_ps, block_acc1);
        let q3_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128((qs_ptr1.add(24) as *const i64).read_unaligned())));
        block_acc1 = _mm256_fmadd_ps(q3_1, x3_ps, block_acc1);
        total_acc1 = _mm256_fmadd_ps(block_acc1, d_vec1, total_acc1);

        x_ptr = x_ptr.add(Q8_BLOCK_SIZE);
    }

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let vlow = _mm256_castps256_ps128(v);
        let vhigh = _mm256_extractf128_ps(v, 1);
        let v128 = _mm_add_ps(vlow, vhigh);
        let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
        _mm_cvtss_f32(v32)
    }

    (hsum256(total_acc0), hsum256(total_acc1))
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
            let mut c = 0;
            while c + 1 < self.out_features {
                let b0 = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                let b1 = &self.blocks[(c + 1) * blocks_per_col..(c + 2) * blocks_per_col];
                let (v0, v1) = vec_dot_q8_2row(b0, b1, x);
                out[c] = v0;
                out[c + 1] = v1;
                c += 2;
            }
            if c < self.out_features {
                let b0 = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                out[c] = vec_dot_q8(b0, x);
            }
        } else {
            let per = self.out_features.div_ceil(threads);
            let blocks = &self.blocks;
            std::thread::scope(|s| {
                for (t, chunk) in out.chunks_mut(per).enumerate() {
                    let start_c = t * per;
                    s.spawn(move || {
                        let mut i = 0;
                        let len = chunk.len();
                        while i + 1 < len {
                            let c0 = start_c + i;
                            let c1 = c0 + 1;
                            let b0 = &blocks[c0 * blocks_per_col..(c0 + 1) * blocks_per_col];
                            let b1 = &blocks[c1 * blocks_per_col..(c1 + 1) * blocks_per_col];
                            let (v0, v1) = vec_dot_q8_2row(b0, b1, x);
                            chunk[i] = v0;
                            chunk[i + 1] = v1;
                            i += 2;
                        }
                        if i < len {
                            let c0 = start_c + i;
                            let b0 = &blocks[c0 * blocks_per_col..(c0 + 1) * blocks_per_col];
                            chunk[i] = vec_dot_q8(b0, x);
                        }
                    });
                }
            });
        }
    }
}

// ---------------------------------------------------------------------------
// K-Quants: Q4_K и Q6_K (256-весовые суперблоки в стиле llama.cpp)
// ---------------------------------------------------------------------------

/// Размер суперблока K-квантования (Q4_K и Q6_K) в стиле llama.cpp.
pub const QK_K: usize = 256;
pub const K_SUB_BLOCKS: usize = 8;
pub const K_SUB_BLOCK_SIZE: usize = 32;

fn pack_6bit_4(v: [u8; 4]) -> [u8; 3] {
    let a = v[0] & 0x3F;
    let b = v[1] & 0x3F;
    let c = v[2] & 0x3F;
    let d = v[3] & 0x3F;
    [
        a | ((b & 0x03) << 6),
        ((b >> 2) & 0x0F) | ((c & 0x0F) << 4),
        ((c >> 4) & 0x03) | (d << 2),
    ]
}

fn unpack_6bit_4(bytes: [u8; 3]) -> [u8; 4] {
    let b0 = bytes[0];
    let b1 = bytes[1];
    let b2 = bytes[2];
    [
        b0 & 0x3F,
        ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2),
        ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4),
        (b2 >> 2) & 0x3F,
    ]
}

/// Суперблок из 256 квантованных значений (Q4_K в стиле llama.cpp).
/// Разбит на 8 подблоков по 32 веса.
/// Каждый подблок имеет собственный 6-битный масштаб и 6-битное смещение (offset/min).
/// Суперблок имеет базовый масштаб `d` (f32) и базовое смещение `dmin` (f32).
///
/// 4-битные кванты упакованы попарно в 128 байт.
/// 8 масштабов и 8 смещений (по 6 бит каждое) упакованы в 12 байт (8 * 6 + 8 * 6 = 96 бит = 12 байт).
/// Итоговый размер структуры: 4 (d) + 4 (dmin) + 12 (scales) + 128 (qs) = 148 байт.
/// Сжатие: ~6.9x относительно FP32 (1024 байта), с точностью заметно выше стандартного Q4_0!
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ4_K {
    pub d: f32,
    pub dmin: f32,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

impl Default for BlockQ4_K {
    fn default() -> Self {
        BlockQ4_K {
            d: 0.0,
            dmin: 0.0,
            scales: [0; 12],
            qs: [0; 128],
        }
    }
}

impl BlockQ4_K {
    pub fn set_scales_and_mins(&mut self, sc: &[u8; 8], mins: &[u8; 8]) {
        let p_sc0 = pack_6bit_4([sc[0], sc[1], sc[2], sc[3]]);
        let p_sc1 = pack_6bit_4([sc[4], sc[5], sc[6], sc[7]]);
        let p_m0 = pack_6bit_4([mins[0], mins[1], mins[2], mins[3]]);
        let p_m1 = pack_6bit_4([mins[4], mins[5], mins[6], mins[7]]);

        self.scales[0..3].copy_from_slice(&p_sc0);
        self.scales[3..6].copy_from_slice(&p_sc1);
        self.scales[6..9].copy_from_slice(&p_m0);
        self.scales[9..12].copy_from_slice(&p_m1);
    }

    pub fn get_scales_and_mins(&self) -> ([u8; 8], [u8; 8]) {
        let u_sc0 = unpack_6bit_4([self.scales[0], self.scales[1], self.scales[2]]);
        let u_sc1 = unpack_6bit_4([self.scales[3], self.scales[4], self.scales[5]]);
        let u_m0 = unpack_6bit_4([self.scales[6], self.scales[7], self.scales[8]]);
        let u_m1 = unpack_6bit_4([self.scales[9], self.scales[10], self.scales[11]]);

        let mut sc = [0u8; 8];
        let mut mins = [0u8; 8];
        sc[0..4].copy_from_slice(&u_sc0);
        sc[4..8].copy_from_slice(&u_sc1);
        mins[0..4].copy_from_slice(&u_m0);
        mins[4..8].copy_from_slice(&u_m1);
        (sc, mins)
    }
}

/// Квантует срез `f32` в суперблоки `BlockQ4_K`.
/// Длина `src` должна быть кратна 256.
pub fn quantize_q4_k(src: &[f32], dst: &mut [BlockQ4_K]) {
    assert!(src.len().is_multiple_of(QK_K), "src len must be multiple of 256");
    assert_eq!(src.len() / QK_K, dst.len(), "dst len mismatch");

    for (chunk, block) in src.as_chunks::<QK_K>().0.iter().zip(dst.iter_mut()) {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];

        for s in 0..8 {
            let sub = &chunk[s * 32..(s + 1) * 32];
            let mut min_val = sub[0];
            let mut max_val = sub[0];
            for &v in &sub[1..] {
                if v < min_val { min_val = v; }
                if v > max_val { max_val = v; }
            }

            if min_val < 0.0 {
                sub_mins[s] = -min_val;
                sub_scales[s] = (max_val - min_val) / 15.0;
            } else {
                sub_mins[s] = 0.0;
                sub_scales[s] = max_val / 15.0;
            }
        }

        let mut max_sc = 0.0f32;
        let mut max_min = 0.0f32;
        for s in 0..8 {
            if sub_scales[s] > max_sc { max_sc = sub_scales[s]; }
            if sub_mins[s] > max_min { max_min = sub_mins[s]; }
        }

        let d = max_sc / 63.0;
        let dmin = max_min / 63.0;
        let inv_d = if d > 0.0 { 63.0 / max_sc } else { 0.0 };
        let inv_dmin = if dmin > 0.0 { 63.0 / max_min } else { 0.0 };

        let mut sc_quant = [0u8; 8];
        let mut min_quant = [0u8; 8];
        for s in 0..8 {
            sc_quant[s] = (sub_scales[s] * inv_d).round().clamp(0.0, 63.0) as u8;
            min_quant[s] = (sub_mins[s] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        block.d = d;
        block.dmin = dmin;
        block.set_scales_and_mins(&sc_quant, &min_quant);
        block.qs.fill(0);

        for s in 0..8 {
            let eff_scale = d * (sc_quant[s] as f32);
            let eff_min = dmin * (min_quant[s] as f32);
            let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };

            for i in 0..32 {
                let val = chunk[s * 32 + i];
                let q = ((val + eff_min) * inv_scale).round().clamp(0.0, 15.0) as u8;
                if s < 4 {
                    let idx = s * 32 + i;
                    block.qs[idx] = (block.qs[idx] & 0xF0) | (q & 0x0F);
                } else {
                    let idx = (s - 4) * 32 + i;
                    block.qs[idx] = (block.qs[idx] & 0x0F) | ((q & 0x0F) << 4);
                }
            }
        }
    }
}

/// Восстанавливает `f32` значения из квантованных суперблоков `BlockQ4_K`.
pub fn dequantize_q4_k(src: &[BlockQ4_K], dst: &mut [f32]) {
    assert_eq!(src.len() * QK_K, dst.len(), "dst len mismatch");

    for (block, chunk) in src.iter().zip(dst.as_chunks_mut::<QK_K>().0.iter_mut()) {
        let (sc, mins) = block.get_scales_and_mins();
        for s in 0..8 {
            let eff_scale = block.d * (sc[s] as f32);
            let eff_min = block.dmin * (mins[s] as f32);
            for i in 0..32 {
                let q = if s < 4 {
                    (block.qs[s * 32 + i] & 0x0F) as f32
                } else {
                    (block.qs[(s - 4) * 32 + i] >> 4) as f32
                };
                chunk[s * 32 + i] = eff_scale * q - eff_min;
            }
        }
    }
}

/// Скалярное произведение вектора на непрерывный срез квантованных блоков Q4_K.
#[inline]
pub fn vec_dot_q4_k(blocks: &[BlockQ4_K], x: &[f32]) -> f32 {
    debug_assert_eq!(blocks.len() * QK_K, x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q4_k_avx2(blocks, x) };
        }
    }
    vec_dot_q4_k_scalar(blocks, x)
}

/// Базовая скалярная реализация скалярного произведения Q4_K.
pub fn vec_dot_q4_k_scalar(blocks: &[BlockQ4_K], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, x_chunk) in blocks.iter().zip(x.as_chunks::<QK_K>().0.iter()) {
        let (sc, mins) = b.get_scales_and_mins();
        for s in 0..8 {
            let eff_scale = b.d * (sc[s] as f32);
            let eff_min = b.dmin * (mins[s] as f32);
            let x_sub = &x_chunk[s * 32..(s + 1) * 32];
            let mut dot = 0.0f32;
            let mut sum_x = 0.0f32;

            for (i, &xi) in x_sub.iter().enumerate().take(32) {
                let q = if s < 4 {
                    (b.qs[s * 32 + i] & 0x0F) as f32
                } else {
                    (b.qs[(s - 4) * 32 + i] >> 4) as f32
                };
                dot += q * xi;
                sum_x += xi;
            }

            sum += eff_scale * dot - eff_min * sum_x;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_avx2(blocks: &[BlockQ4_K], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    #[inline]
    unsafe fn hsum_ps256(v: __m256) -> f32 {
        let vlow = _mm256_castps256_ps128(v);
        let vhigh = _mm256_extractf128_ps(v, 1);
        let v128 = _mm_add_ps(vlow, vhigh);
        let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
        _mm_cvtss_f32(v32)
    }

    let mut total_sum = 0.0f32;
    let mut x_ptr = x.as_ptr();
    let mask_low = _mm_set1_epi8(0x0F);

    for b in blocks {
        let (sc, mins) = b.get_scales_and_mins();

        for s in 0..8 {
            let eff_scale = b.d * (sc[s] as f32);
            let eff_min = b.dmin * (mins[s] as f32);

            let x0 = _mm256_loadu_ps(x_ptr);
            let x1 = _mm256_loadu_ps(x_ptr.add(8));
            let x2 = _mm256_loadu_ps(x_ptr.add(16));
            let x3 = _mm256_loadu_ps(x_ptr.add(24));

            let sum_x256 = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            let sum_x = hsum_ps256(sum_x256);

            let qs_offset = if s < 4 { s * 32 } else { (s - 4) * 32 };
            let raw0 = _mm_loadu_si128(b.qs.as_ptr().add(qs_offset) as *const __m128i);
            let raw1 = _mm_loadu_si128(b.qs.as_ptr().add(qs_offset + 16) as *const __m128i);

            let (q_bytes0, q_bytes1) = if s < 4 {
                (_mm_and_si128(raw0, mask_low), _mm_and_si128(raw1, mask_low))
            } else {
                (
                    _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_low),
                    _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_low),
                )
            };

            let q0_ps = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_bytes0));
            let q1_ps = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_bytes0, 8)));
            let q2_ps = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_bytes1));
            let q3_ps = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_bytes1, 8)));

            let mut dot_acc = _mm256_mul_ps(q0_ps, x0);
            dot_acc = _mm256_fmadd_ps(q1_ps, x1, dot_acc);
            dot_acc = _mm256_fmadd_ps(q2_ps, x2, dot_acc);
            dot_acc = _mm256_fmadd_ps(q3_ps, x3, dot_acc);

            let dot = hsum_ps256(dot_acc);

            total_sum += eff_scale * dot - eff_min * sum_x;
            x_ptr = x_ptr.add(32);
        }
    }

    total_sum
}

/// Квантованная матрица весов в формате Q4_K (256-весовые суперблоки).
#[allow(non_camel_case_types)]
#[derive(Clone, Debug)]
pub struct QuantizedMatrixQ4_K {
    pub in_features: usize,
    pub out_features: usize,
    pub blocks: Vec<BlockQ4_K>,
}

impl QuantizedMatrixQ4_K {
    pub fn from_f32(in_features: usize, out_features: usize, weights: &[f32]) -> Self {
        assert_eq!(in_features * out_features, weights.len());
        assert!(in_features.is_multiple_of(QK_K), "in_features must be multiple of 256");

        let blocks_per_col = in_features / QK_K;
        let mut blocks = vec![BlockQ4_K::default(); out_features * blocks_per_col];

        let mut col_buf = vec![0.0f32; in_features];
        for c in 0..out_features {
            for r in 0..in_features {
                col_buf[r] = weights[r * out_features + c];
            }
            let dst = &mut blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            quantize_q4_k(&col_buf, dst);
        }

        QuantizedMatrixQ4_K {
            in_features,
            out_features,
            blocks,
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.in_features * self.out_features];
        let blocks_per_col = self.in_features / QK_K;
        let mut col_buf = vec![0.0f32; self.in_features];

        for c in 0..self.out_features {
            let src = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            dequantize_q4_k(src, &mut col_buf);
            for r in 0..self.in_features {
                out[r * self.out_features + c] = col_buf[r];
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.in_features, x.len());
        assert_eq!(self.out_features, out.len());

        let blocks_per_col = self.in_features / QK_K;
        let work = self.in_features * self.out_features;
        let threads = crate::gemm::num_threads()
            .min(self.out_features)
            .min((work / 65536).max(1));

        if threads <= 1 {
            for (c, out_val) in out.iter_mut().enumerate() {
                let col_blocks = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                *out_val = vec_dot_q4_k(col_blocks, x);
            }
        } else {
            let blocks = &self.blocks;
            let out_ptr = out.as_mut_ptr() as usize;
            crate::pool::ThreadPool::global().par_for(self.out_features, |start, end| {
                let out_slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start) };
                for (out_val, c) in out_slice.iter_mut().zip(start..end) {
                    let col_blocks = &blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                    *out_val = vec_dot_q4_k(col_blocks, x);
                }
            });
        }
    }
}

/// Суперблок из 256 квантованных значений (Q3_K в стиле llama.cpp).
/// Разбит на 16 подблоков по 16 весов.
/// Каждый вес квантуется в 3 бита (значения -4..+3):
/// - 2 младших бита хранятся в `qs: [u8; 64]` (по 4 веса на байт).
/// - 1 старший бит хранится в `hmask: [u8; 32]` (по 8 весов на байт).
///
/// Каждый подблок имеет собственный 6-битный масштаб в `scales: [u8; 12]`.
/// Суперблок имеет базовый масштаб `d: f32`.
///
/// Размер структуры: 4 (d) + 12 (scales) + 32 (hmask) + 64 (qs) = 112 байт.
/// Сжатие: ~3.5 бита на вес (вместо 32 бит в FP32, сжатие 9.14x!).
/// Сокращает размер 1.5B модели с 903 МБ до ~640 МБ.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ3_K {
    pub hmask: [u8; 32],
    pub qs: [u8; 64],
    pub scales: [u8; 12],
    pub d: f32,
}

impl Default for BlockQ3_K {
    fn default() -> Self {
        BlockQ3_K {
            hmask: [0; 32],
            qs: [0; 64],
            scales: [0; 12],
            d: 0.0,
        }
    }
}

impl BlockQ3_K {
    pub fn set_scales(&mut self, sc: &[u8; 16]) {
        for g in 0..4 {
            let p = pack_6bit_4([sc[g * 4], sc[g * 4 + 1], sc[g * 4 + 2], sc[g * 4 + 3]]);
            self.scales[g * 3..(g + 1) * 3].copy_from_slice(&p);
        }
    }

    pub fn get_scales(&self) -> [u8; 16] {
        let mut sc = [0u8; 16];
        for g in 0..4 {
            let u = unpack_6bit_4([self.scales[g * 3], self.scales[g * 3 + 1], self.scales[g * 3 + 2]]);
            sc[g * 4..(g + 1) * 4].copy_from_slice(&u);
        }
        sc
    }
}

/// Квантует срез `f32` в суперблоки `BlockQ3_K`.
pub fn quantize_q3_k(src: &[f32], dst: &mut [BlockQ3_K]) {
    assert!(src.len().is_multiple_of(QK_K), "src len must be multiple of 256");
    assert_eq!(src.len() / QK_K, dst.len(), "dst len mismatch");

    for (chunk, block) in src.as_chunks::<QK_K>().0.iter().zip(dst.iter_mut()) {
        let mut sub_scales = [0.0f32; 16];
        for s in 0..16 {
            let sub = &chunk[s * 16..(s + 1) * 16];
            let mut amax = 0.0f32;
            for &v in sub {
                let av = v.abs();
                if av > amax { amax = av; }
            }
            // Коды Q3_K центрированы в 4 и лежат в [0, 7], то есть покрывают [-4·s, +3·s].
            // При s = amax/4 верхний конец был всего +0.75·amax, и положительный экстремум
            // подблока молча обрезался — ошибка одного знака на каждом таком весе.
            // s = amax/3 покрывает [-1.33·amax, +amax]: клиппинга нет, шаг квантования чуть грубее.
            sub_scales[s] = amax / 3.0;
        }

        let mut max_sc = 0.0f32;
        for &s in &sub_scales {
            if s > max_sc { max_sc = s; }
        }

        let d = max_sc / 63.0;
        let inv_d = if d > 0.0 { 63.0 / max_sc } else { 0.0 };

        let mut sc_quant = [0u8; 16];
        for (s, &sub_sc) in sub_scales.iter().enumerate() {
            sc_quant[s] = (sub_sc * inv_d).round().clamp(0.0, 63.0) as u8;
        }

        block.d = d;
        block.set_scales(&sc_quant);
        block.hmask.fill(0);
        block.qs.fill(0);

        for (s, &sc_val) in sc_quant.iter().enumerate() {
            let eff_scale = d * (sc_val as f32);
            let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };

            for i in 0..16 {
                let w = s * 16 + i;
                let val = chunk[w];
                let q = if eff_scale > 0.0 {
                    (val * inv_scale + 4.0).round().clamp(0.0, 7.0) as u8
                } else {
                    4
                };
                let low_2 = q & 0x03;
                let high_1 = (q >> 2) & 0x01;

                block.qs[w / 4] |= low_2 << ((w % 4) * 2);
                block.hmask[w / 8] |= high_1 << (w % 8);
            }
        }
    }
}

/// Восстанавливает `f32` значения из суперблоков `BlockQ3_K`.
pub fn dequantize_q3_k(src: &[BlockQ3_K], dst: &mut [f32]) {
    assert_eq!(src.len() * QK_K, dst.len(), "dst len mismatch");

    for (block, chunk) in src.iter().zip(dst.as_chunks_mut::<QK_K>().0.iter_mut()) {
        let sc = block.get_scales();
        for (s, &sc_val) in sc.iter().enumerate() {
            let eff_scale = block.d * (sc_val as f32);
            for i in 0..16 {
                let w = s * 16 + i;
                let low_2 = (block.qs[w / 4] >> ((w % 4) * 2)) & 0x03;
                let high_1 = (block.hmask[w / 8] >> (w % 8)) & 0x01;
                let q = (low_2 | (high_1 << 2)) as f32;
                chunk[w] = eff_scale * (q - 4.0);
            }
        }
    }
}

/// Скалярное произведение вектора на непрерывный срез квантованных блоков Q3_K.
#[inline]
pub fn vec_dot_q3_k(blocks: &[BlockQ3_K], x: &[f32]) -> f32 {
    debug_assert_eq!(blocks.len() * QK_K, x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q3_k_avx2(blocks, x) };
        }
    }
    vec_dot_q3_k_scalar(blocks, x)
}

pub fn vec_dot_q3_k_scalar(blocks: &[BlockQ3_K], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, x_chunk) in blocks.iter().zip(x.as_chunks::<QK_K>().0.iter()) {
        let sc = b.get_scales();
        for (s, &sc_val) in sc.iter().enumerate() {
            let eff_scale = b.d * (sc_val as f32);
            let mut dot = 0.0f32;
            for i in 0..16 {
                let w = s * 16 + i;
                let low_2 = (b.qs[w / 4] >> ((w % 4) * 2)) & 0x03;
                let high_1 = (b.hmask[w / 8] >> (w % 8)) & 0x01;
                let q = (low_2 | (high_1 << 2)) as f32;
                dot += (q - 4.0) * x_chunk[w];
            }
            sum += eff_scale * dot;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q3_k_avx2(blocks: &[BlockQ3_K], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    #[inline]
    unsafe fn hsum_ps256(v: __m256) -> f32 {
        let vlow = _mm256_castps256_ps128(v);
        let vhigh = _mm256_extractf128_ps(v, 1);
        let v128 = _mm_add_ps(vlow, vhigh);
        let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
        _mm_cvtss_f32(v32)
    }

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut x_ptr = x.as_ptr();

    let count_low = _mm256_set_epi32(14, 12, 10, 8, 6, 4, 2, 0);
    let count_high = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let mask_low = _mm256_set1_epi32(0x03);
    let mask_high = _mm256_set1_epi32(0x01);
    let four_i32 = _mm256_set1_epi32(4);

    for b in blocks {
        let sc = b.get_scales();
        let base_d = b.d;

        for (s, &sc_val) in sc.iter().enumerate() {
            let eff_scale = base_d * (sc_val as f32);
            let eff_scale_vec = _mm256_set1_ps(eff_scale);

            // 4 байта qs содержат 16 2-битных значений
            let qs_bytes = *(b.qs.as_ptr().add(s * 4) as *const [u8; 4]);
            let qs_lo_val = u16::from_le_bytes([qs_bytes[0], qs_bytes[1]]) as i32;
            let qs_hi_val = u16::from_le_bytes([qs_bytes[2], qs_bytes[3]]) as i32;

            // 2 байта hmask содержат 16 1-битных значений
            let hmask_bytes = *(b.hmask.as_ptr().add(s * 2) as *const [u8; 2]);
            let h_lo_val = hmask_bytes[0] as i32;
            let h_hi_val = hmask_bytes[1] as i32;

            // Первые 8 весов: параллельная распаковка low и high бит через AVX2
            let qs_lo_vec = _mm256_set1_epi32(qs_lo_val);
            let low0 = _mm256_and_si256(_mm256_srlv_epi32(qs_lo_vec, count_low), mask_low);

            let h_lo_vec = _mm256_set1_epi32(h_lo_val);
            let high0 = _mm256_and_si256(_mm256_srlv_epi32(h_lo_vec, count_high), mask_high);

            let q0_i32 = _mm256_or_si256(low0, _mm256_slli_epi32(high0, 2));
            let q0_centered = _mm256_sub_epi32(q0_i32, four_i32);
            let q0 = _mm256_cvtepi32_ps(q0_centered);

            // Вторые 8 весов: параллельная распаковка low и high бит через AVX2
            let qs_hi_vec = _mm256_set1_epi32(qs_hi_val);
            let low1 = _mm256_and_si256(_mm256_srlv_epi32(qs_hi_vec, count_low), mask_low);

            let h_hi_vec = _mm256_set1_epi32(h_hi_val);
            let high1 = _mm256_and_si256(_mm256_srlv_epi32(h_hi_vec, count_high), mask_high);

            let q1_i32 = _mm256_or_si256(low1, _mm256_slli_epi32(high1, 2));
            let q1_centered = _mm256_sub_epi32(q1_i32, four_i32);
            let q1 = _mm256_cvtepi32_ps(q1_centered);

            let x0 = _mm256_loadu_ps(x_ptr);
            let x1 = _mm256_loadu_ps(x_ptr.add(8));

            let dot0 = _mm256_mul_ps(q0, x0);
            let dot1 = _mm256_fmadd_ps(q1, x1, dot0);

            if s % 2 == 0 {
                acc0 = _mm256_fmadd_ps(dot1, eff_scale_vec, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(dot1, eff_scale_vec, acc1);
            }

            x_ptr = x_ptr.add(16);
        }
    }

    let total_acc = _mm256_add_ps(acc0, acc1);
    hsum_ps256(total_acc)
}

/// Квантованная матрица весов в формате Q3_K (256-весовые суперблоки, 3.5 бита/вес).
#[allow(non_camel_case_types)]
#[derive(Clone, Debug)]
pub struct QuantizedMatrixQ3_K {
    pub in_features: usize,
    pub out_features: usize,
    pub blocks: Vec<BlockQ3_K>,
}

impl QuantizedMatrixQ3_K {
    pub fn from_f32(in_features: usize, out_features: usize, weights: &[f32]) -> Self {
        assert_eq!(in_features * out_features, weights.len());
        assert!(in_features.is_multiple_of(QK_K), "in_features must be multiple of 256");

        let blocks_per_col = in_features / QK_K;
        let mut blocks = vec![BlockQ3_K::default(); out_features * blocks_per_col];

        let mut col_buf = vec![0.0f32; in_features];
        for c in 0..out_features {
            for r in 0..in_features {
                col_buf[r] = weights[r * out_features + c];
            }
            let dst = &mut blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            quantize_q3_k(&col_buf, dst);
        }

        QuantizedMatrixQ3_K {
            in_features,
            out_features,
            blocks,
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.in_features * self.out_features];
        let blocks_per_col = self.in_features / QK_K;
        let mut col_buf = vec![0.0f32; self.in_features];

        for c in 0..self.out_features {
            let src = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            dequantize_q3_k(src, &mut col_buf);
            for r in 0..self.in_features {
                out[r * self.out_features + c] = col_buf[r];
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.in_features, x.len());
        assert_eq!(self.out_features, out.len());

        let blocks_per_col = self.in_features / QK_K;
        let work = self.in_features * self.out_features;
        let threads = crate::gemm::num_threads()
            .min(self.out_features)
            .min((work / 65536).max(1));

        if threads <= 1 {
            for (c, out_val) in out.iter_mut().enumerate() {
                let col_blocks = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                *out_val = vec_dot_q3_k(col_blocks, x);
            }
        } else {
            let blocks = &self.blocks;
            let out_ptr = out.as_mut_ptr() as usize;
            crate::pool::ThreadPool::global().par_for(self.out_features, |start, end| {
                let out_slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start) };
                for (out_val, c) in out_slice.iter_mut().zip(start..end) {
                    let col_blocks = &blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                    *out_val = vec_dot_q3_k(col_blocks, x);
                }
            });
        }
    }
}

/// Суперблок из 256 квантованных значений (Q6_K в стиле llama.cpp).
/// Разбит на 16 подблоков по 16 весов.
/// Каждый вес квантуется в 6 бит:
/// - 4 младших бита хранятся в `ql: [u8; 128]` (по 2 веса на байт).
/// - 2 старших бита хранятся в `qh: [u8; 64]` (по 4 веса на байт).
///
/// Каждый подблок имеет собственный 8-битный масштаб в `scales: [i8; 16]`.
/// Суперблок имеет базовый масштаб `d: f32`.
///
/// Размер структуры: 4 (d) + 16 (scales) + 64 (qh) + 128 (ql) = 212 байт.
/// Сжатие: ~4.83x относительно FP32, с практически нулевой потерей точности (<0.1% деградации).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ6_K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: f32,
}

impl Default for BlockQ6_K {
    fn default() -> Self {
        BlockQ6_K {
            ql: [0; 128],
            qh: [0; 64],
            scales: [0; 16],
            d: 0.0,
        }
    }
}

/// Квантует срез `f32` в суперблоки `BlockQ6_K`.
pub fn quantize_q6_k(src: &[f32], dst: &mut [BlockQ6_K]) {
    assert!(src.len().is_multiple_of(QK_K), "src len must be multiple of 256");
    assert_eq!(src.len() / QK_K, dst.len(), "dst len mismatch");

    for (chunk, block) in src.as_chunks::<QK_K>().0.iter().zip(dst.iter_mut()) {
        let mut sub_scales = [0.0f32; 16];
        for s in 0..16 {
            let sub = &chunk[s * 16..(s + 1) * 16];
            let mut amax = 0.0f32;
            for &v in sub {
                let av = v.abs();
                if av > amax { amax = av; }
            }
            sub_scales[s] = amax / 31.0;
        }

        let mut max_sc = 0.0f32;
        for &s in &sub_scales {
            if s > max_sc { max_sc = s; }
        }

        let d = max_sc / 127.0;
        let inv_d = if d > 0.0 { 127.0 / max_sc } else { 0.0 };

        for (s, &sub_sc) in sub_scales.iter().enumerate() {
            block.scales[s] = (sub_sc * inv_d).round().clamp(-128.0, 127.0) as i8;
        }
        block.d = d;
        block.ql.fill(0);
        block.qh.fill(0);

        for s in 0..16 {
            let eff_scale = d * (block.scales[s] as f32);
            let inv_scale = if eff_scale != 0.0 { 1.0 / eff_scale } else { 0.0 };

            for i in 0..16 {
                let w_idx = s * 16 + i;
                let q = (chunk[w_idx] * inv_scale + 32.0).round().clamp(0.0, 63.0) as u8;

                if w_idx < 128 {
                    block.ql[w_idx] = (block.ql[w_idx] & 0xF0) | (q & 0x0F);
                } else {
                    block.ql[w_idx - 128] = (block.ql[w_idx - 128] & 0x0F) | ((q & 0x0F) << 4);
                }

                let k = w_idx / 64;
                let j = w_idx % 64;
                block.qh[j] |= ((q >> 4) & 0x03) << (k * 2);
            }
        }
    }
}

/// Восстанавливает `f32` значения из суперблоков `BlockQ6_K`.
pub fn dequantize_q6_k(src: &[BlockQ6_K], dst: &mut [f32]) {
    assert_eq!(src.len() * QK_K, dst.len(), "dst len mismatch");

    for (block, chunk) in src.iter().zip(dst.as_chunks_mut::<QK_K>().0.iter_mut()) {
        for s in 0..16 {
            let eff_scale = block.d * (block.scales[s] as f32);
            for i in 0..16 {
                let w_idx = s * 16 + i;
                let ql_part = if w_idx < 128 {
                    block.ql[w_idx] & 0x0F
                } else {
                    block.ql[w_idx - 128] >> 4
                };
                let k = w_idx / 64;
                let j = w_idx % 64;
                let qh_part = (block.qh[j] >> (k * 2)) & 0x03;
                let q = (ql_part | (qh_part << 4)) as f32;
                chunk[w_idx] = eff_scale * (q - 32.0);
            }
        }
    }
}

/// Скалярное произведение вектора на непрерывный срез квантованных блоков Q6_K.
#[inline]
pub fn vec_dot_q6_k(blocks: &[BlockQ6_K], x: &[f32]) -> f32 {
    debug_assert_eq!(blocks.len() * QK_K, x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q6_k_avx2(blocks, x) };
        }
    }
    vec_dot_q6_k_scalar(blocks, x)
}

pub fn vec_dot_q6_k_scalar(blocks: &[BlockQ6_K], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, x_chunk) in blocks.iter().zip(x.as_chunks::<QK_K>().0.iter()) {
        for s in 0..16 {
            let eff_scale = b.d * (b.scales[s] as f32);
            let mut dot = 0.0f32;
            for i in 0..16 {
                let w_idx = s * 16 + i;
                let ql_part = if w_idx < 128 {
                    b.ql[w_idx] & 0x0F
                } else {
                    b.ql[w_idx - 128] >> 4
                };
                let k = w_idx / 64;
                let j = w_idx % 64;
                let qh_part = (b.qh[j] >> (k * 2)) & 0x03;
                let q = (ql_part | (qh_part << 4)) as f32;
                dot += (q - 32.0) * x_chunk[w_idx];
            }
            sum += eff_scale * dot;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_avx2(blocks: &[BlockQ6_K], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    #[inline]
    unsafe fn hsum_ps256(v: __m256) -> f32 {
        let vlow = _mm256_castps256_ps128(v);
        let vhigh = _mm256_extractf128_ps(v, 1);
        let v128 = _mm_add_ps(vlow, vhigh);
        let v64 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_add_ss(v64, _mm_shuffle_ps(v64, v64, 0x55));
        _mm_cvtss_f32(v32)
    }

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut x_ptr = x.as_ptr();
    let thirty_two = _mm256_set1_ps(32.0);

    for b in blocks {
        for s in 0..16 {
            let eff_scale = b.d * (b.scales[s] as f32);
            let eff_scale_vec = _mm256_set1_ps(eff_scale);

            let mut q_arr = [0.0f32; 16];
            for (i, slot) in q_arr.iter_mut().enumerate() {
                let w_idx = s * 16 + i;
                let ql_part = if w_idx < 128 {
                    b.ql[w_idx] & 0x0F
                } else {
                    b.ql[w_idx - 128] >> 4
                };
                let k = w_idx / 64;
                let j = w_idx % 64;
                let qh_part = (b.qh[j] >> (k * 2)) & 0x03;
                *slot = (ql_part | (qh_part << 4)) as f32;
            }

            let q0 = _mm256_sub_ps(_mm256_loadu_ps(q_arr.as_ptr()), thirty_two);
            let q1 = _mm256_sub_ps(_mm256_loadu_ps(q_arr.as_ptr().add(8)), thirty_two);

            let x0 = _mm256_loadu_ps(x_ptr);
            let x1 = _mm256_loadu_ps(x_ptr.add(8));

            let dot0 = _mm256_mul_ps(q0, x0);
            let dot1 = _mm256_fmadd_ps(q1, x1, dot0);

            if s % 2 == 0 {
                acc0 = _mm256_fmadd_ps(dot1, eff_scale_vec, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(dot1, eff_scale_vec, acc1);
            }
            x_ptr = x_ptr.add(16);
        }
    }

    let total_acc = _mm256_add_ps(acc0, acc1);
    hsum_ps256(total_acc)
}

/// Квантованная матрица весов в формате Q6_K.
#[allow(non_camel_case_types)]
#[derive(Clone, Debug)]
pub struct QuantizedMatrixQ6_K {
    pub in_features: usize,
    pub out_features: usize,
    pub blocks: Vec<BlockQ6_K>,
}

impl QuantizedMatrixQ6_K {
    pub fn from_f32(in_features: usize, out_features: usize, weights: &[f32]) -> Self {
        assert_eq!(in_features * out_features, weights.len());
        assert!(in_features.is_multiple_of(QK_K), "in_features must be multiple of 256");

        let blocks_per_col = in_features / QK_K;
        let mut blocks = vec![BlockQ6_K::default(); out_features * blocks_per_col];

        let mut col_buf = vec![0.0f32; in_features];
        for c in 0..out_features {
            for r in 0..in_features {
                col_buf[r] = weights[r * out_features + c];
            }
            let dst = &mut blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            quantize_q6_k(&col_buf, dst);
        }

        QuantizedMatrixQ6_K {
            in_features,
            out_features,
            blocks,
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.in_features * self.out_features];
        let blocks_per_col = self.in_features / QK_K;
        let mut col_buf = vec![0.0f32; self.in_features];

        for c in 0..self.out_features {
            let src = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
            dequantize_q6_k(src, &mut col_buf);
            for r in 0..self.in_features {
                out[r * self.out_features + c] = col_buf[r];
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.in_features, x.len());
        assert_eq!(self.out_features, out.len());

        let blocks_per_col = self.in_features / QK_K;
        let work = self.in_features * self.out_features;
        let threads = crate::gemm::num_threads()
            .min(self.out_features)
            .min((work / 65536).max(1));

        if threads <= 1 {
            for (c, out_val) in out.iter_mut().enumerate() {
                let col_blocks = &self.blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                *out_val = vec_dot_q6_k(col_blocks, x);
            }
        } else {
            let blocks = &self.blocks;
            let out_ptr = out.as_mut_ptr() as usize;
            crate::pool::ThreadPool::global().par_for(self.out_features, |start, end| {
                let out_slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start) };
                for (out_val, c) in out_slice.iter_mut().zip(start..end) {
                    let col_blocks = &blocks[c * blocks_per_col..(c + 1) * blocks_per_col];
                    *out_val = vec_dot_q6_k(col_blocks, x);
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
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();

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

        let weights: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();

        let qmat = QuantizedMatrixQ8::from_f32(in_dim, out_dim, &weights);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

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
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();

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
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin()).collect();
        let w: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31).cos() * 2.5).collect();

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
    fn vec_dot_q4_2row_matches_single_and_scalar() {
        let n = 256;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin()).collect();
        let w0: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31).cos() * 2.5).collect();
        let w1: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.43).sin() * 1.8).collect();

        let mut b0 = vec![BlockQ4::default(); n / Q4_BLOCK_SIZE];
        let mut b1 = vec![BlockQ4::default(); n / Q4_BLOCK_SIZE];
        quantize_q4(&w0, &mut b0);
        quantize_q4(&w1, &mut b1);

        let (r0, r1) = vec_dot_q4_2row(&b0, &b1, &x);
        let s0 = vec_dot_q4(&b0, &x);
        let s1 = vec_dot_q4(&b1, &x);

        assert!((r0 - s0).abs() < 1e-4, "r0 {r0} vs s0 {s0}");
        assert!((r1 - s1).abs() < 1e-4, "r1 {r1} vs s1 {s1}");
    }

    #[test]
    fn vec_dot_q8_2row_matches_single_and_scalar() {
        let n = 256;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).sin()).collect();
        let w0: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.27).cos() * 2.0).collect();
        let w1: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin() * 1.5).collect();

        let mut b0 = vec![BlockQ8::default(); n / Q8_BLOCK_SIZE];
        let mut b1 = vec![BlockQ8::default(); n / Q8_BLOCK_SIZE];
        quantize_q8(&w0, &mut b0);
        quantize_q8(&w1, &mut b1);

        let (r0, r1) = vec_dot_q8_2row(&b0, &b1, &x);
        let s0 = vec_dot_q8(&b0, &x);
        let s1 = vec_dot_q8(&b1, &x);

        assert!((r0 - s0).abs() < 1e-4, "r0 {r0} vs s0 {s0}");
        assert!((r1 - s1).abs() < 1e-4, "r1 {r1} vs s1 {s1}");
    }

    #[test]
    fn quantized_matrix_matvec_matches_f32_q4() {
        let in_dim = 64;
        let out_dim = 32;

        let weights: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();

        let qmat = QuantizedMatrixQ4::from_f32(in_dim, out_dim, &weights);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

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

    #[test]
    fn quantize_and_dequantize_roundtrip_q4_k() {
        let src: Vec<f32> = (0..256)
            .map(|i| ((i as f32 % 37.0) - 18.0) * 0.1)
            .collect();

        let mut blocks = vec![BlockQ4_K::default(); 1];
        quantize_q4_k(&src, &mut blocks);

        let mut reconstructed = vec![0.0f32; 256];
        dequantize_q4_k(&blocks, &mut reconstructed);

        let mut max_err = 0.0f32;
        for i in 0..256 {
            let err = (src[i] - reconstructed[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 0.25, "Q4_K roundtrip max error too large: {max_err}");
    }

    #[test]
    fn vec_dot_q4_k_scalar_matches_fast() {
        let w: Vec<f32> = (0..256).map(|i| ((i as f32 % 23.0) - 11.0) * 0.15).collect();
        let x: Vec<f32> = (0..256).map(|i| ((i as f32 % 19.0) - 9.0) * 0.1).collect();

        let mut blocks = vec![BlockQ4_K::default(); 1];
        quantize_q4_k(&w, &mut blocks);

        let scalar = vec_dot_q4_k_scalar(&blocks, &x);
        let fast = vec_dot_q4_k(&blocks, &x);

        assert!(
            (scalar - fast).abs() < 1e-3,
            "scalar {scalar} vs fast {fast}, diff {}",
            (scalar - fast).abs()
        );
    }

    #[test]
    fn quantized_matrix_matvec_matches_f32_q4_k() {
        let in_dim = 256;
        let out_dim = 32;

        let weights: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();

        let qmat = QuantizedMatrixQ4_K::from_f32(in_dim, out_dim, &weights);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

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
                diff < 0.35 || rel < 0.15,
                "out[{c}] expected {}, got {}, diff {diff}",
                expected[c],
                got[c]
            );
        }
    }

    #[test]
    fn quantize_and_dequantize_roundtrip_q6_k() {
        let src: Vec<f32> = (0..256)
            .map(|i| ((i as f32 % 37.0) - 18.0) * 0.1)
            .collect();

        let mut blocks = vec![BlockQ6_K::default(); 1];
        quantize_q6_k(&src, &mut blocks);

        let mut reconstructed = vec![0.0f32; 256];
        dequantize_q6_k(&blocks, &mut reconstructed);

        let mut max_err = 0.0f32;
        for i in 0..256 {
            let err = (src[i] - reconstructed[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 0.1, "Q6_K roundtrip max error too large: {max_err}");
    }

    #[test]
    fn quantized_matrix_matvec_matches_f32_q6_k() {
        let in_dim = 256;
        let out_dim = 32;

        let weights: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();

        let qmat = QuantizedMatrixQ6_K::from_f32(in_dim, out_dim, &weights);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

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
                diff < 0.2 || rel < 0.1,
                "out[{c}] expected {}, got {}, diff {diff}",
                expected[c],
                got[c]
            );
        }
    }

    #[test]
    fn quantize_and_dequantize_roundtrip_q3_k() {
        let src: Vec<f32> = (0..256)
            .map(|i| ((i as f32 % 37.0) - 18.0) * 0.1)
            .collect();

        let mut blocks = vec![BlockQ3_K::default(); 1];
        quantize_q3_k(&src, &mut blocks);

        let mut reconstructed = vec![0.0f32; 256];
        dequantize_q3_k(&blocks, &mut reconstructed);

        let mut max_err = 0.0f32;
        for i in 0..256 {
            let err = (src[i] - reconstructed[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 0.6, "Q3_K roundtrip max error too large: {max_err}");
    }

    #[test]
    fn vec_dot_q3_k_scalar_matches_fast() {
        let n = 256 * 16; // 16 blocks (4096 elements)
        let w: Vec<f32> = (0..n).map(|i| ((i as f32 % 23.0) - 11.0) * 0.15).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 % 19.0) - 9.0) * 0.1).collect();

        let mut blocks = vec![BlockQ3_K::default(); n / QK_K];
        quantize_q3_k(&w, &mut blocks);

        let scalar = vec_dot_q3_k_scalar(&blocks, &x);
        let fast = vec_dot_q3_k(&blocks, &x);

        assert!(
            (scalar - fast).abs() < 1e-3,
            "scalar {scalar} vs fast {fast}, diff {}",
            (scalar - fast).abs()
        );
    }

    #[test]
    fn vec_dot_q3_k_speed_benchmark() {
        use std::time::Instant;

        let n = 256 * 64; // 64 blocks = 16384 elements
        let w: Vec<f32> = (0..n).map(|i| ((i as f32 % 31.0) - 15.0) * 0.1).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 % 17.0) - 8.0) * 0.2).collect();

        let mut blocks = vec![BlockQ3_K::default(); n / QK_K];
        quantize_q3_k(&w, &mut blocks);

        let iters = if cfg!(debug_assertions) { 100 } else { 2000 };

        let t0 = Instant::now();
        let mut s_acc = 0.0f32;
        for _ in 0..iters {
            s_acc += vec_dot_q3_k_scalar(&blocks, &x);
        }
        let t_scalar = t0.elapsed();

        let t1 = Instant::now();
        let mut f_acc = 0.0f32;
        for _ in 0..iters {
            f_acc += vec_dot_q3_k(&blocks, &x);
        }
        let t_fast = t1.elapsed();

        assert!((s_acc - f_acc).abs() < 1.0);
        let speedup = t_scalar.as_secs_f64() / t_fast.as_secs_f64();
        println!(
            "\n[Q3_K Benchmark] Scalar: {:?}, AVX2 Fast: {:?}, Speedup: {:.2}x",
            t_scalar, t_fast, speedup
        );
        if !cfg!(debug_assertions) {
            assert!(speedup > 1.2, "Expected SIMD speedup > 1.2x in release, got {:.2}x", speedup);
        }
    }

    #[test]
    fn quantized_matrix_matvec_matches_f32_q3_k() {
        let in_dim = 256;
        let out_dim = 32;

        let weights: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();

        let qmat = QuantizedMatrixQ3_K::from_f32(in_dim, out_dim, &weights);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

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
                diff < 0.5 || rel < 0.2,
                "out[{c}] expected {}, got {}, diff {diff}",
                expected[c],
                got[c]
            );
        }
    }

    #[test]
    fn vec_dot_q4_q8_matches_scalar_and_approximates_f32() {
        let n = 32 * 8; // 8 блоков = 256 весов
        let w: Vec<f32> = (0..n).map(|i| ((i as f32 % 17.0) - 8.0) * 0.15).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 % 19.0) - 9.0) * 0.1).collect();

        let mut blocks_q4 = vec![BlockQ4::default(); n / Q4_BLOCK_SIZE];
        quantize_q4(&w, &mut blocks_q4);

        let mut blocks_q8 = vec![BlockQ8::default(); n / Q8_BLOCK_SIZE];
        quantize_q8(&x, &mut blocks_q8);

        let scalar = vec_dot_q4_q8_scalar(&blocks_q4, &blocks_q8);
        let fast = vec_dot_q4_q8(&blocks_q4, &blocks_q8);

        // Целочисленный AVX2 результат должен строго совпадать со скалярным целочисленным
        assert!(
            (scalar - fast).abs() < 1e-3,
            "scalar {scalar} vs fast {fast} differ by {}",
            (scalar - fast).abs()
        );

        // И должен быть очень близок к прямому dot product на f32
        let f32_dot: f32 = w.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        let rel_err = (f32_dot - fast).abs() / (f32_dot.abs() + 1e-5);
        assert!(rel_err < 0.1 || (f32_dot - fast).abs() < 1.0);
    }
}

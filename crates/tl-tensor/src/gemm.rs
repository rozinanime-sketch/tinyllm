//! Умножение матриц на CPU.
//! Вычисляет `out += op(A) * op(B)`, где op(A) имеет размер m×k, op(B) — k×n.
//!
//! Если `a_trans`, то A хранится как k×m (и мы используем её транспонированной).
//! Если `b_trans`, то B хранится как n×k.
//!
//! Большие умножения делятся по строкам результата между потоками.
//! Число потоков: переменная окружения `TL_THREADS`, иначе все ядра.

use std::sync::OnceLock;

/// Меньше стольких умножений-сложений поток не окупает свой запуск (~десятки микросекунд).
const MIN_WORK_PER_THREAD: usize = 1 << 18;

pub fn num_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TL_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn gemm(
    a: &[f32],
    a_trans: bool,
    b: &[f32],
    b_trans: bool,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    gemm_threads(a, a_trans, b, b_trans, out, m, k, n, num_threads());
}

/// `batch` независимых умножений подряд в памяти (головы внимания: [B, H, T, T] и т. п.).
/// Маленькие умножения выгоднее раздать потокам целиком, чем делить каждое по строкам.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_batched(
    a: &[f32],
    a_trans: bool,
    b: &[f32],
    b_trans: bool,
    out: &mut [f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) {
    let one = |bi: usize, o: &mut [f32]| {
        gemm_threads(&a[bi * m * k..(bi + 1) * m * k], a_trans, &b[bi * k * n..(bi + 1) * k * n], b_trans, o, m, k, n, 1)
    };
    let threads = num_threads().min(batch).min((batch * m * k * n / MIN_WORK_PER_THREAD).max(1));
    if threads <= 1 || m * k * n >= MIN_WORK_PER_THREAD * num_threads() {
        // одно умножение и так большое: пусть параллелится внутри
        for (bi, o) in out.chunks_mut(m * n).enumerate() {
            gemm(&a[bi * m * k..(bi + 1) * m * k], a_trans, &b[bi * k * n..(bi + 1) * k * n], b_trans, o, m, k, n);
        }
        return;
    }
    let per = batch.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, block) in out.chunks_mut(per * m * n).enumerate() {
            s.spawn(move || {
                for (j, o) in block.chunks_mut(m * n).enumerate() {
                    one(t * per + j, o);
                }
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn gemm_threads(
    a: &[f32],
    a_trans: bool,
    b: &[f32],
    b_trans: bool,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    max_threads: usize,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    if m == 1 {
        gemv_1x(a, b, b_trans, out, k, n, max_threads);
        return;
    }

    if b_trans {
        // Скалярные произведения строк (единственный накопитель) компилятор не векторизует,
        // поэтому дешевле один раз транспонировать B (O(k·n)) и пойти по быстрой ветке.
        let mut bt = vec![0.0f32; k * n];
        for j in 0..n {
            for kk in 0..k {
                bt[kk * n + j] = b[j * k + kk];
            }
        }
        return gemm_threads(a, a_trans, &bt, false, out, m, k, n, max_threads);
    }

    let threads = max_threads.min(m).min((m * k * n / MIN_WORK_PER_THREAD).max(1));
    if threads <= 1 {
        gemm_rows(a, a_trans, b, out, 0, m, k, n);
        return;
    }
    let rows_per = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, block) in out.chunks_mut(rows_per * n).enumerate() {
            let i0 = t * rows_per;
            let i1 = i0 + block.len() / n;
            s.spawn(move || gemm_rows(a, a_trans, b, block, i0, i1, k, n));
        }
    });
}

/// Специализированное умножение вектора на матрицу (m=1): out[j] += sum_k a[k] * B(k, j).
/// При m=1 (генерация токенов по одному) деление по строкам даёт всего 1 поток.
/// Здесь параллелим по столбцам `out` (размер n = d_model, d_ff или vocab_size).
fn gemv_1x(
    a: &[f32],
    b: &[f32],
    b_trans: bool,
    out: &mut [f32],
    k: usize,
    n: usize,
    max_threads: usize,
) {
    let threads = max_threads.min(n.div_ceil(16)).min((k * n / MIN_WORK_PER_THREAD).max(1));
    if threads <= 1 {
        gemv_1x_chunk(a, b, b_trans, out, 0, n, k);
        return;
    }
    let cols_per = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, block) in out.chunks_mut(cols_per).enumerate() {
            let j0 = t * cols_per;
            let j1 = j0 + block.len();
            s.spawn(move || gemv_1x_chunk(a, b, b_trans, block, j0, j1, k));
        }
    });
}

fn gemv_1x_chunk(a: &[f32], b: &[f32], b_trans: bool, out: &mut [f32], j0: usize, j1: usize, k: usize) {
    if b_trans {
        // B хранится как [n, k]: для каждого j строка B лежит подряд в памяти — скалярное произведение!
        for (idx, j) in (j0..j1).enumerate() {
            // Software prefetch следующей строки матрицы B в кэш L1
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if j + 1 < j1 {
                    let next_row = b.as_ptr().add((j + 1) * k);
                    core::arch::x86_64::_mm_prefetch(next_row as *const i8, core::arch::x86_64::_MM_HINT_T0);
                }
            }

            let b_row = &b[j * k..(j + 1) * k];
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut sum3 = 0.0f32;
            let chunks = k / 16;
            for c in 0..chunks {
                let off = c * 16;
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if off + 32 < k {
                        core::arch::x86_64::_mm_prefetch(b_row.as_ptr().add(off + 32) as *const i8, core::arch::x86_64::_MM_HINT_T0);
                    }
                }

                let a16: &[f32; 16] = a[off..off + 16].try_into().unwrap();
                let b16: &[f32; 16] = b_row[off..off + 16].try_into().unwrap();
                sum0 = a16[0].mul_add(b16[0], sum0);
                sum1 = a16[1].mul_add(b16[1], sum1);
                sum2 = a16[2].mul_add(b16[2], sum2);
                sum3 = a16[3].mul_add(b16[3], sum3);
                sum0 = a16[4].mul_add(b16[4], sum0);
                sum1 = a16[5].mul_add(b16[5], sum1);
                sum2 = a16[6].mul_add(b16[6], sum2);
                sum3 = a16[7].mul_add(b16[7], sum3);
                sum0 = a16[8].mul_add(b16[8], sum0);
                sum1 = a16[9].mul_add(b16[9], sum1);
                sum2 = a16[10].mul_add(b16[10], sum2);
                sum3 = a16[11].mul_add(b16[11], sum3);
                sum0 = a16[12].mul_add(b16[12], sum0);
                sum1 = a16[13].mul_add(b16[13], sum1);
                sum2 = a16[14].mul_add(b16[14], sum2);
                sum3 = a16[15].mul_add(b16[15], sum3);
            }
            let mut dot = (sum0 + sum1) + (sum2 + sum3);
            for kk in chunks * 16..k {
                dot = a[kk].mul_add(b_row[kk], dot);
            }
            out[idx] += dot;
        }
    } else {
        // B хранится как [k, n]: out[j] += sum_kk a[kk] * b[kk * n + j]
        let total_n = b.len() / k;
        for k0 in (0..k).step_by(KC) {
            let kc = (k0 + KC).min(k) - k0;
            for kk in k0..k0 + kc {
                let av = a[kk];
                let b_slice = &b[kk * total_n + j0..kk * total_n + j1];
                let len = j1 - j0;
                let chunks = len / 8;
                for c in 0..chunks {
                    let off = c * 8;
                    let o8: &mut [f32; 8] = (&mut out[off..off + 8]).try_into().unwrap();
                    let b8: &[f32; 8] = b_slice[off..off + 8].try_into().unwrap();
                    o8[0] = av.mul_add(b8[0], o8[0]);
                    o8[1] = av.mul_add(b8[1], o8[1]);
                    o8[2] = av.mul_add(b8[2], o8[2]);
                    o8[3] = av.mul_add(b8[3], o8[3]);
                    o8[4] = av.mul_add(b8[4], o8[4]);
                    o8[5] = av.mul_add(b8[5], o8[5]);
                    o8[6] = av.mul_add(b8[6], o8[6]);
                    o8[7] = av.mul_add(b8[7], o8[7]);
                }
                for j in chunks * 8..len {
                    out[j] = av.mul_add(b_slice[j], out[j]);
                }
            }
        }
    }
}

/// Ширина плитки по столбцам и высота по k: плитка B (KC × NC × 4 байта = 256 КБ)
/// помещается в кэш L2 и переиспользуется всеми строками результата.
const NC: usize = 256;
const KC: usize = 256;
/// Микроплитка результата MR × NR живёт в регистрах: 4 × 16 float = 8 регистров AVX.
const MR: usize = 4;
const NR: usize = 16;

/// Строки i0..i1 результата; `out` — только эти строки.
///
/// Идём плитками B (они остаются в кэше) и считаем результат микроплитками 4×16:
/// сумма копится в регистрах на всю длину плитки по k, а в память пишется один раз.
/// Строки A для микроплитки заранее «упаковываются» подряд, чтобы читать их без скачков.
#[allow(clippy::too_many_arguments)]
fn gemm_rows(a: &[f32], a_trans: bool, b: &[f32], out: &mut [f32], i0: usize, i1: usize, k: usize, n: usize) {
    let m = a.len() / k;
    let a_at = |i: usize, kk: usize| if a_trans { a[kk * m + i] } else { a[i * k + kk] };
    let mut pack = vec![0.0f32; KC * MR];
    for j0 in (0..n).step_by(NC) {
        let j1 = (j0 + NC).min(n);
        for k0 in (0..k).step_by(KC) {
            let kc = (k0 + KC).min(k) - k0;
            let mut i = i0;
            while i + MR <= i1 {
                for kk in 0..kc {
                    for r in 0..MR {
                        pack[kk * MR + r] = a_at(i + r, k0 + kk);
                    }
                }
                let mut j = j0;
                while j + NR <= j1 {
                    let mut acc = [[0.0f32; NR]; MR];
                    for kk in 0..kc {
                        let row = (k0 + kk) * n + j;
                        let bs: &[f32; NR] = b[row..row + NR].try_into().unwrap();
                        let ap: &[f32; MR] = pack[kk * MR..kk * MR + MR].try_into().unwrap();
                        for r in 0..MR {
                            for c in 0..NR {
                                // mul_add — одна инструкция FMA; `a * b + c` компилятор сам не склеивает
                                acc[r][c] = ap[r].mul_add(bs[c], acc[r][c]);
                            }
                        }
                    }
                    for (r, acc_row) in acc.iter().enumerate() {
                        let o = (i + r - i0) * n + j;
                        for (dst, &v) in out[o..o + NR].iter_mut().zip(acc_row) {
                            *dst += v;
                        }
                    }
                    j += NR;
                }
                // хвост по столбцам (меньше NR)
                if j < j1 {
                    for r in 0..MR {
                        let o = (i + r - i0) * n;
                        let dst = &mut out[o + j..o + j1];
                        for kk in 0..kc {
                            let av = pack[kk * MR + r];
                            let bs = &b[(k0 + kk) * n + j..(k0 + kk) * n + j1];
                            for (d, &bv) in dst.iter_mut().zip(bs) {
                                *d = av.mul_add(bv, *d);
                            }
                        }
                    }
                }
                i += MR;
            }
            // хвост по строкам (меньше MR)
            for i in i..i1 {
                let o = (i - i0) * n;
                let dst = &mut out[o + j0..o + j1];
                for kk in k0..k0 + kc {
                    let av = a_at(i, kk);
                    for (d, &bv) in dst.iter_mut().zip(&b[kk * n + j0..kk * n + j1]) {
                        *d = av.mul_add(bv, *d);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Сравнение с наивным умножением на «неудобных» размерах (хвосты по строкам и столбцам,
    /// несколько плиток по k и n) во всех режимах транспонирования.
    #[test]
    fn matches_naive_on_awkward_sizes() {
        let mut seed = 1u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        for &(m, k, n) in &[(1, 1, 1), (5, 7, 3), (9, 300, 37), (13, 520, 290), (64, 64, 64)] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
            for (a_t, b_t) in [(false, false), (true, false), (false, true), (true, true)] {
                let at = |i: usize, kk: usize| if a_t { a[kk * m + i] } else { a[i * k + kk] };
                let bt = |kk: usize, j: usize| if b_t { b[j * k + kk] } else { b[kk * n + j] };
                let mut out = vec![1.0f32; m * n]; // gemm прибавляет к out
                gemm(&a, a_t, &b, b_t, &mut out, m, k, n);
                for i in 0..m {
                    for j in 0..n {
                        let want: f32 = 1.0 + (0..k).map(|kk| at(i, kk) * bt(kk, j)).sum::<f32>();
                        let got = out[i * n + j];
                        assert!((got - want).abs() < 1e-3, "{m}x{k}x{n} {a_t}/{b_t} [{i},{j}]: {got} vs {want}");
                    }
                }
            }
        }
    }
}

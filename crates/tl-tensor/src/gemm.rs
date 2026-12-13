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
/// Проверено замером: на малых формах 12 потоков давали вдвое меньше GFLOPS, чем один.
const MIN_WORK_PER_THREAD: usize = 1 << 22;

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

/// Одно умножение строго в один поток — для базового случая Штрассена,
/// где параллельность уже обеспечена семью независимыми произведениями.
pub(crate) fn gemm_single(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    gemm_threads(a, false, b, false, out, m, k, n, 1);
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

    // Пустое внутреннее измерение: [m, 0] × [0, n] — нулевая матрица. `out` уже заполнен
    // вызывающим, а продолжение делило бы на k.
    if m == 0 || n == 0 || k == 0 {
        return;
    }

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
    let chunks = m.div_ceil(rows_per);
    // Считаем на общем пуле потоков, а не создаём потоки заново на каждый вызов:
    // при сотнях мелких умножений (Штрассен, батчи) `spawn` съедал больше, чем сама работа.
    let out_ptr = out.as_mut_ptr() as usize;
    // Пул всегда будит всех воркеров, поэтому он выгоден только когда работы
    // хватает на все ядра. Иначе дешевле создать ровно столько потоков, сколько нужно.
    let use_pool = threads >= num_threads();
    let on_pool = use_pool && crate::pool::ThreadPool::global().try_par_for(chunks, |c0, c1| {
        for c in c0..c1 {
            let i0 = c * rows_per;
            let i1 = (i0 + rows_per).min(m);
            // Safety: диапазоны строк не пересекаются, поэтому срезы независимы.
            let block = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(i0 * n), (i1 - i0) * n)
            };
            gemm_rows(a, a_trans, b, block, i0, i1, k, n);
        }
    });
    if !on_pool {
        // Пул занят другим вызывающим — считаем своими потоками, как раньше.
        std::thread::scope(|s| {
            for (t, block) in out.chunks_mut(rows_per * n).enumerate() {
                let i0 = t * rows_per;
                let i1 = i0 + block.len() / n;
                s.spawn(move || gemm_rows(a, a_trans, b, block, i0, i1, k, n));
            }
        });
    }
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
        let kcb = kc();
        for k0 in (0..k).step_by(kcb) {
            let kc = (k0 + kcb).min(k) - k0;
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
/// Размеры плиток по столбцам и по k. Вынесены в функции, чтобы их можно было
/// свипнуть из окружения (`TL_GEMM_NC`, `TL_GEMM_KC`) без пересборки.
fn nc() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TL_GEMM_NC").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}

fn kc() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TL_GEMM_KC").ok().and_then(|v| v.parse().ok()).unwrap_or(128))
}
/// Микроплитка результата MR × NR живёт в регистрах: 6 × 16 float = 12 регистров AVX
/// из 16 доступных. Больше аккумуляторов — больше независимых цепочек FMA, меньше простоев.
const MR: usize = 6;
const NR: usize = 16;

/// Микроядро 4×16 на AVX2.
///
/// Восемь YMM-аккумуляторов держат всю плитку результата в регистрах, поэтому на шаг
/// по k приходится 8 FMA, 2 загрузки B и 4 трансляции A. Из обычного Rust такой код
/// LLVM не собирает: он не знает, что 64 аккумулятора влезают в 16 регистров, и
/// начинает выгружать их в стек.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// Есть ли AVX2 и FMA. Проверка кэшируется: сама по себе она небесплатна.
    pub fn available() -> bool {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    }

    /// `out[row0..row0+4][j..j+16] += Σ_kk pack[kk][0..4] · b[(k0+kk)·n + j..j+16]`.
    ///
    /// # Safety
    /// Только при `available()`. В `out` должно быть не меньше
    /// `(row0 + 4) · n + j + 16` элементов, в `b` — `(k0 + kc) · n + j + 16`.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn micro_4x16(
        pack: &[f32],
        b: &[f32],
        out: &mut [f32],
        bt_stride: usize,
        out_stride: usize,
        row0: usize,
        kc: usize,
        bt_col: usize,
        out_col: usize,
    ) {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; 6];
            // Один шаг по k: 6 трансляций A, 2 загрузки B, 12 FMA.
            // Макрос вместо цикла — чтобы развернуть k вручную: LLVM сам не разворачивает,
            // а накладные расходы цикла (add/cmp/jne) при 12 FMA на итерацию заметны.
            macro_rules! step {
                ($kk:expr) => {{
                    let row = $kk * bt_stride + bt_col;
                    let b0 = _mm256_loadu_ps(b.as_ptr().add(row));
                    let b1 = _mm256_loadu_ps(b.as_ptr().add(row + 8));
                    let p = pack.as_ptr().add($kk * 6);
                    for r in 0..6 {
                        let a = _mm256_broadcast_ss(&*p.add(r));
                        acc[r][0] = _mm256_fmadd_ps(a, b0, acc[r][0]);
                        acc[r][1] = _mm256_fmadd_ps(a, b1, acc[r][1]);
                    }
                }};
            }
            let mut kk = 0;
            while kk + 4 <= kc {
                step!(kk);
                step!(kk + 1);
                step!(kk + 2);
                step!(kk + 3);
                kk += 4;
            }
            while kk < kc {
                step!(kk);
                kk += 1;
            }
            for (r, a) in acc.iter().enumerate() {
                let o = out.as_mut_ptr().add((row0 + r) * out_stride + out_col);
                _mm256_storeu_ps(o, _mm256_add_ps(_mm256_loadu_ps(o), a[0]));
                _mm256_storeu_ps(o.add(8), _mm256_add_ps(_mm256_loadu_ps(o.add(8)), a[1]));
            }
        }
    }
}

/// Одна микроплитка 4×16 по уже упакованной B-плитке.
///
/// `bt` — упакованная плитка B: строка `kk` лежит подряд с шагом `bt_stride`.
/// `out` — блок результата с шагом `out_stride`, пишем столбцы `out_col..out_col+16`.
#[allow(clippy::too_many_arguments)]
fn micro_tile(
    simd: bool,
    pack: &[f32],
    bt: &[f32],
    out: &mut [f32],
    bt_stride: usize,
    out_stride: usize,
    row0: usize,
    kc: usize,
    bt_col: usize,
    out_col: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd && avx2::available() {
            // Safety: границы проверены вызывающей стороной (см. условия циклов в gemm_rows).
            unsafe { avx2::micro_4x16(pack, bt, out, bt_stride, out_stride, row0, kc, bt_col, out_col) };
            return;
        }
    }
    let mut acc = [[0.0f32; NR]; MR];
    for kk in 0..kc {
        let row = kk * bt_stride + bt_col;
        let bs: &[f32; NR] = bt[row..row + NR].try_into().unwrap();
        let ap: &[f32; MR] = pack[kk * MR..kk * MR + MR].try_into().unwrap();
        for (r, row) in acc.iter_mut().enumerate() {
            for c in 0..NR {
                // mul_add — одна инструкция FMA; `a * b + c` компилятор сам не склеивает
                row[c] = ap[r].mul_add(bs[c], row[c]);
            }
        }
    }
    for (r, acc_row) in acc.iter().enumerate() {
        let o = (row0 + r) * out_stride + out_col;
        for (dst, &v) in out[o..o + NR].iter_mut().zip(acc_row) {
            *dst += v;
        }
    }
}

/// Аварийный режим без SIMD и без упаковки: `TL_GEMM_PLAIN=1`.
/// Нужен для сравнения и на случай, если на конкретном CPU SIMD-ветка ведёт себя странно.
fn plain_mode() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("TL_GEMM_PLAIN").map(|v| v != "0").unwrap_or(false))
}

/// Строки i0..i1 результата; `out` — только эти строки.
///
/// Порядок плиток: B (NC по столбцам × KC по k) → микроплитки 4×16.
///
/// Плитка B при большом `n` **упаковывается** в непрерывный буфер: в исходной
/// матрице строки отстоят друг от друга на `n` (для n = 2048 это 8 КБ), из-за чего
/// кэш-линия расходуется на четверть, а TLB не справляется. После упаковки шаг
/// строк — `nc` (≤ 1 КБ). При малом `n` упаковка не окупается: копирование съедает
/// больше, чем экономит, и она отключается.
#[allow(clippy::too_many_arguments)]
fn gemm_rows(a: &[f32], a_trans: bool, b: &[f32], out: &mut [f32], i0: usize, i1: usize, k: usize, n: usize) {
    let m = a.len() / k;
    let a_at = |i: usize, kk: usize| if a_trans { a[kk * m + i] } else { a[i * k + kk] };
    let (kcb, ncb) = (kc(), nc());
    let mut pack = vec![0.0f32; kcb * MR];
    let mut bpack = vec![0.0f32; kcb * ncb];
    // Шаг строк меньше 2 КБ — прыжков по памяти нет, упаковывать нечего.
    let plain = plain_mode();
    let pack_b = !plain && n > 512;
    let simd = !plain;
    for j0 in (0..n).step_by(ncb) {
        let j1 = (j0 + ncb).min(n);
        let nc = j1 - j0;
        for k0 in (0..k).step_by(kcb) {
            let kc = (k0 + kcb).min(k) - k0;
            // `bt` — панель B: строка kk начинается с kk * bt_stride и содержит nc столбцов.
            let (bt, bt_stride): (&[f32], usize) = if pack_b {
                for kk in 0..kc {
                    let src = &b[(k0 + kk) * n + j0..(k0 + kk) * n + j1];
                    bpack[kk * nc..kk * nc + nc].copy_from_slice(src);
                }
                (&bpack[..kc * nc], nc)
            } else {
                // Срез от (k0·n + j0): строка kk панели оказывается на смещении kk·n.
                (&b[k0 * n + j0..], n)
            };
            let mut i = i0;
            while i + MR <= i1 {
                for kk in 0..kc {
                    for r in 0..MR {
                        pack[kk * MR + r] = a_at(i + r, k0 + kk);
                    }
                }
                let mut j = 0;
                while j + NR <= nc {
                    micro_tile(simd, &pack, bt, out, bt_stride, n, i - i0, kc, j, j0 + j);
                    j += NR;
                }
                // хвост по столбцам (меньше NR)
                if j < nc {
                    for r in 0..MR {
                        let o = (i - i0 + r) * n;
                        let dst = &mut out[o + j0 + j..o + j1];
                        for kk in 0..kc {
                            let av = pack[kk * MR + r];
                            let bs = &bt[kk * bt_stride + j..kk * bt_stride + nc];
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
                for kk in 0..kc {
                    let av = a_at(i, k0 + kk);
                    let bs = &bt[kk * bt_stride..kk * bt_stride + nc];
                    for (d, &bv) in dst.iter_mut().zip(bs) {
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

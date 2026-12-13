//! Умножение матриц по алгоритму Штрассена.
//!
//! Классическое умножение блока 2×2 требует 8 умножений, Штрассен обходится 7 ценой
//! 18 сложений. На уровне `d` это `(7/8)^d` от объёма умножений.
//!
//! # Что здесь устроено не так, как в наивной версии
//!
//! 1. **Прямые операнды передаются срезами со шагом** — `A11`, `A22`, `B11`, `B22`
//!    не копируются, копируются только суммы.
//! 2. **Скретч-арена** выделяется один раз и переиспользуется рекурсией.
//! 3. **Семь произведений считаются параллельно** — они независимы, это идеальная
//!    параллельность 7-way, а базовый gemm при этом работает в один поток. Иначе
//!    получается наоборот: рекурсия последовательная, а каждое из 49 базовых
//!    умножений заново поднимает пул потоков.

use crate::gemm::{gemm, gemm_single, num_threads};

/// Порог, ниже которого рекурсия уступает обычному gemm (`TL_STRASSEN_MIN_BLOCK`).
fn min_block() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TL_STRASSEN_MIN_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}

/// `out += a · b`, где `a` — m×k, `b` — k×n, всё row-major.
/// `depth` — сколько уровней Штрассена делать (0 — просто gemm).
pub fn gemm_strassen(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize, depth: usize) {
    let even = m.is_multiple_of(2) && k.is_multiple_of(2) && n.is_multiple_of(2);
    let min_block = min_block();
    let splittable = depth > 0 && even && m >= min_block && k >= min_block && n >= min_block;
    let threads = num_threads();

    if !splittable {
        let mut scratch = vec![0.0f32; scratch_size(m, k, n, depth, false)];
        rec(a, k, b, n, out, n, m, k, n, depth, &mut scratch, false);
        return;
    }
    // Параллельные произведения включаются только явно: замерено, что они ХУЖЕ
    // последовательной рекурсии, потому что семь независимых умножений разносят
    // рабочий набор по памяти (7 × 2048² × 4 Б = 117 МБ при L3 в 16 МБ).
    let parallel = std::env::var("TL_STRASSEN_PARALLEL").map(|v| v != "0").unwrap_or(false);
    if threads <= 1 || !parallel {
        let mut scratch = vec![0.0f32; scratch_size(m, k, n, depth, false)];
        rec(a, k, b, n, out, n, m, k, n, depth, &mut scratch, false);
        return;
    }
    parallel_level(a, k, b, n, out, n, m, k, n, depth);
}

/// Сколько скретча нужно: 7 произведений + 2 суммы + запас под копии базового случая.
/// При параллельном уровне — семь независимых детских областей.
fn scratch_size(m: usize, k: usize, n: usize, depth: usize, parallel: bool) -> usize {
    if depth == 0 || m < 2 || k < 2 || n < 2 {
        return m * k + k * n + m * n;
    }
    let (m1, k1, n1) = (m / 2, k / 2, n / 2);
    let level = 7 * m1 * n1 + 2 * (m1 * k1).max(k1 * n1);
    let child = scratch_size(m1, k1, n1, depth - 1, false);
    level + if parallel { 7 * child } else { child }
}

/// `dst = a + sign·b` для подматриц `rows×cols` с шагами `la` и `lb`.
#[allow(clippy::too_many_arguments)]
fn combine(a: &[f32], la: usize, b: &[f32], lb: usize, dst: &mut [f32], rows: usize, cols: usize, sign: f32) {
    for r in 0..rows {
        let ar = &a[r * la..r * la + cols];
        let br = &b[r * lb..r * lb + cols];
        let dr = &mut dst[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dr[c] = ar[c] + sign * br[c];
        }
    }
}

/// `out[r0.., c0..] += sign · src` (src непрерывный, `rows×cols`).
#[allow(clippy::too_many_arguments)]
fn add_quad(src: &[f32], out: &mut [f32], lo: usize, r0: usize, c0: usize, rows: usize, cols: usize, sign: f32) {
    for r in 0..rows {
        let sr = &src[r * cols..(r + 1) * cols];
        let base = (r0 + r) * lo + c0;
        let dr = &mut out[base..base + cols];
        for c in 0..cols {
            dr[c] += sign * sr[c];
        }
    }
}

fn copy_into(src: &[f32], ld: usize, dst: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        dst[r * cols..(r + 1) * cols].copy_from_slice(&src[r * ld..r * ld + cols]);
    }
}

/// База рекурсии: обычный gemm. `single` — заставить его работать в один поток.
#[allow(clippy::too_many_arguments)]
fn base(a: &[f32], la: usize, b: &[f32], lb: usize, out: &mut [f32], lo: usize, m: usize, k: usize, n: usize, scratch: &mut [f32], single: bool) {
    let run = |x: &[f32], y: &[f32], o: &mut [f32]| {
        if single {
            gemm_single(x, y, o, m, k, n);
        } else {
            gemm(x, false, y, false, o, m, k, n);
        }
    };
    if la == k && lb == n && lo == n {
        run(a, b, out);
        return;
    }
    let (ab_end, bb_end, ob_end) = (m * k, m * k + k * n, m * k + k * n + m * n);
    if scratch.len() < ob_end {
        let mut ab = vec![0.0f32; m * k];
        let mut bb = vec![0.0f32; k * n];
        let mut ob = vec![0.0f32; m * n];
        copy_into(a, la, &mut ab, m, k);
        copy_into(b, lb, &mut bb, k, n);
        run(&ab, &bb, &mut ob);
        add_quad(&ob, out, lo, 0, 0, m, n, 1.0);
        return;
    }
    let (ab, rest) = scratch.split_at_mut(ab_end);
    let (bb, rest) = rest.split_at_mut(bb_end - ab_end);
    let (ob, _) = rest.split_at_mut(ob_end - bb_end);
    copy_into(a, la, ab, m, k);
    copy_into(b, lb, bb, k, n);
    for v in ob.iter_mut() {
        *v = 0.0;
    }
    run(ab, bb, ob);
    add_quad(ob, out, lo, 0, 0, m, n, 1.0);
}

/// Сборка четвертей результата из семи произведений.
fn assemble(products: &[f32], out: &mut [f32], lo: usize, m1: usize, n1: usize) {
    let prod_len = m1 * n1;
    let p = |i: usize| &products[i * prod_len..(i + 1) * prod_len];
    // C11 = M1 + M4 − M5 + M7
    for (i, sign) in [(0, 1.0), (3, 1.0), (4, -1.0), (6, 1.0)] {
        add_quad(p(i), out, lo, 0, 0, m1, n1, sign);
    }
    // C12 = M3 + M5
    for (i, sign) in [(2, 1.0), (4, 1.0)] {
        add_quad(p(i), out, lo, 0, n1, m1, n1, sign);
    }
    // C21 = M2 + M4
    for (i, sign) in [(1, 1.0), (3, 1.0)] {
        add_quad(p(i), out, lo, m1, 0, m1, n1, sign);
    }
    // C22 = M1 − M2 + M3 + M6
    for (i, sign) in [(0, 1.0), (1, -1.0), (2, 1.0), (5, 1.0)] {
        add_quad(p(i), out, lo, m1, n1, m1, n1, sign);
    }
}

#[allow(clippy::too_many_arguments)]
fn rec(a: &[f32], la: usize, b: &[f32], lb: usize, out: &mut [f32], lo: usize, m: usize, k: usize, n: usize, depth: usize, scratch: &mut [f32], single: bool) {
    let even = m.is_multiple_of(2) && k.is_multiple_of(2) && n.is_multiple_of(2);
    let min_block = min_block();
    if depth == 0 || !even || m < min_block || k < min_block || n < min_block {
        base(a, la, b, lb, out, lo, m, k, n, scratch, single);
        return;
    }

    let (m1, k1, n1) = (m / 2, k / 2, n / 2);
    let prod_len = m1 * n1;
    let sum_len = (m1 * k1).max(k1 * n1);
    let level_len = 7 * prod_len + 2 * sum_len;
    let (level, rest) = scratch.split_at_mut(level_len);
    let (products, sums) = level.split_at_mut(7 * prod_len);
    let (sum_a, sum_b) = sums.split_at_mut(sum_len);
    for v in products.iter_mut() {
        *v = 0.0;
    }

    let (a11, a12) = (a, &a[k1..]);
    let (a21, a22) = (&a[m1 * la..], &a[m1 * la + k1..]);
    let (b11, b12) = (b, &b[n1..]);
    let (b21, b22) = (&b[k1 * lb..], &b[k1 * lb + n1..]);

    let mut run = |idx: usize, x: &[f32], lx: usize, y: &[f32], ly: usize| {
        let p = &mut products[idx * prod_len..(idx + 1) * prod_len];
        rec(x, lx, y, ly, p, n1, m1, k1, n1, depth - 1, rest, single);
    };

    combine(a11, la, a22, la, &mut sum_a[..m1 * k1], m1, k1, 1.0);
    combine(b11, lb, b22, lb, &mut sum_b[..k1 * n1], k1, n1, 1.0);
    run(0, &sum_a[..m1 * k1], k1, &sum_b[..k1 * n1], n1);

    combine(a21, la, a22, la, &mut sum_a[..m1 * k1], m1, k1, 1.0);
    run(1, &sum_a[..m1 * k1], k1, b11, lb);

    combine(b12, lb, b22, lb, &mut sum_b[..k1 * n1], k1, n1, -1.0);
    run(2, a11, la, &sum_b[..k1 * n1], n1);

    combine(b21, lb, b11, lb, &mut sum_b[..k1 * n1], k1, n1, -1.0);
    run(3, a22, la, &sum_b[..k1 * n1], n1);

    combine(a11, la, a12, la, &mut sum_a[..m1 * k1], m1, k1, 1.0);
    run(4, &sum_a[..m1 * k1], k1, b22, lb);

    combine(a21, la, a11, la, &mut sum_a[..m1 * k1], m1, k1, -1.0);
    combine(b11, lb, b12, lb, &mut sum_b[..k1 * n1], k1, n1, 1.0);
    run(5, &sum_a[..m1 * k1], k1, &sum_b[..k1 * n1], n1);

    combine(a12, la, a22, la, &mut sum_a[..m1 * k1], m1, k1, -1.0);
    combine(b21, lb, b22, lb, &mut sum_b[..k1 * n1], k1, n1, 1.0);
    run(6, &sum_a[..m1 * k1], k1, &sum_b[..k1 * n1], n1);

    assemble(products, out, lo, m1, n1);
}

/// Верхний уровень в многопотоке: семь произведений — семь независимых задач,
/// каждая со своей областью скретча; базовый gemm внутри работает в один поток.
#[allow(clippy::too_many_arguments)]
fn parallel_level(a: &[f32], la: usize, b: &[f32], lb: usize, out: &mut [f32], lo: usize, m: usize, k: usize, n: usize, depth: usize) {
    let (m1, k1, n1) = (m / 2, k / 2, n / 2);
    let prod_len = m1 * n1;
    let sum_len = (m1 * k1).max(k1 * n1);
    let level_len = 7 * prod_len;
    let child = scratch_size(m1, k1, n1, depth - 1, false);
    let mut scratch = vec![0.0f32; level_len + 7 * child];
    let (products, rest) = scratch.split_at_mut(level_len);

    let (a11, a12) = (a, &a[k1..]);
    let (a21, a22) = (&a[m1 * la..], &a[m1 * la + k1..]);
    let (b11, b12) = (b, &b[n1..]);
    let (b21, b22) = (&b[k1 * lb..], &b[k1 * lb + n1..]);

    // Суммы считаются заранее: семь задач не должны делить одни буферы.
    let mut t = vec![0.0f32; 10 * sum_len];
    let (sa, sb) = t.split_at_mut(5 * sum_len);
    // A-суммы: 0 = A11+A22, 1 = A21+A22, 2 = A11+A12, 3 = A21−A11, 4 = A12−A22
    combine(a11, la, a22, la, &mut sa[0..m1 * k1], m1, k1, 1.0);
    combine(a21, la, a22, la, &mut sa[sum_len..sum_len + m1 * k1], m1, k1, 1.0);
    combine(a11, la, a12, la, &mut sa[2 * sum_len..2 * sum_len + m1 * k1], m1, k1, 1.0);
    combine(a21, la, a11, la, &mut sa[3 * sum_len..3 * sum_len + m1 * k1], m1, k1, -1.0);
    combine(a12, la, a22, la, &mut sa[4 * sum_len..4 * sum_len + m1 * k1], m1, k1, -1.0);
    // B-суммы: 0 = B11+B22, 1 = B12−B22, 2 = B21−B11, 3 = B11+B12, 4 = B21+B22
    combine(b11, lb, b22, lb, &mut sb[0..k1 * n1], k1, n1, 1.0);
    combine(b12, lb, b22, lb, &mut sb[sum_len..sum_len + k1 * n1], k1, n1, -1.0);
    combine(b21, lb, b11, lb, &mut sb[2 * sum_len..2 * sum_len + k1 * n1], k1, n1, -1.0);
    combine(b11, lb, b12, lb, &mut sb[3 * sum_len..3 * sum_len + k1 * n1], k1, n1, 1.0);
    combine(b21, lb, b22, lb, &mut sb[4 * sum_len..4 * sum_len + k1 * n1], k1, n1, 1.0);

    let sa = |i: usize| -> &[f32] { &sa[i * sum_len..i * sum_len + m1 * k1] };
    let sb = |i: usize| -> &[f32] { &sb[i * sum_len..i * sum_len + k1 * n1] };
    let jobs: [(&[f32], usize, &[f32], usize); 7] = [
        (sa(0), k1, sb(0), n1),  // M1
        (sa(1), k1, b11, lb),    // M2
        (a11, la, sb(1), n1),    // M3
        (a22, la, sb(2), n1),    // M4
        (sa(2), k1, b22, lb),    // M5
        (sa(3), k1, sb(3), n1),  // M6
        (sa(4), k1, sb(4), n1),  // M7
    ];

    let chunks: Vec<&mut [f32]> = products.chunks_mut(prod_len).collect();
    let scratch_chunks: Vec<&mut [f32]> = rest.chunks_mut(child).collect();
    std::thread::scope(|s| {
        for ((pc, sc), (x, lx, y, ly)) in chunks.into_iter().zip(scratch_chunks).zip(jobs) {
            s.spawn(move || {
                rec(x, lx, y, ly, pc, n1, m1, k1, n1, depth - 1, sc, true);
            });
        }
    });

    assemble(products, out, lo, m1, n1);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    #[test]
    fn matches_gemm() {
        for &(m, k, n, depth) in &[(512, 512, 512, 1), (512, 512, 512, 2), (300, 260, 220, 1), (256, 256, 256, 1), (1024, 1024, 1024, 2)] {
            let mut seed = 7u64;
            let a: Vec<f32> = (0..m * k).map(|_| pseudo(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| pseudo(&mut seed)).collect();

            let mut want = vec![0.0f32; m * n];
            gemm(&a, false, &b, false, &mut want, m, k, n);

            let mut got = vec![0.0f32; m * n];
            gemm_strassen(&a, &b, &mut got, m, k, n, depth);

            let worst = want.iter().zip(&got).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
            assert!(worst / scale < 1e-5, "{m}x{k}x{n} depth {depth}: расхождение {worst} при масштабе {scale}");
        }
    }
}

//! Параллельная обработка независимых строк.

use crate::gemm::num_threads;

/// Меньше стольких элементов на поток параллелить невыгодно.
const MIN_ELEMS_PER_THREAD: usize = 1 << 16;

/// Вызывает `f(номер строки, строка)` для каждой строки длины `row` буфера `out`,
/// раздавая блоки строк потокам. `cost` — примерная работа на строку (в элементах).
pub(crate) fn par_rows(out: &mut [f32], row: usize, cost: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = if row == 0 { 0 } else { out.len() / row };
    let threads = num_threads().min(rows).min((rows * cost / MIN_ELEMS_PER_THREAD).max(1));
    if threads <= 1 {
        for (r, chunk) in out.chunks_mut(row).enumerate() {
            f(r, chunk);
        }
        return;
    }
    let per = rows.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        for (t, block) in out.chunks_mut(per * row).enumerate() {
            s.spawn(move || {
                for (j, chunk) in block.chunks_mut(row).enumerate() {
                    f(t * per + j, chunk);
                }
            });
        }
    });
}

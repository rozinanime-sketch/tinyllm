//! Вспомогательные функции для форм и broadcasting (в стиле NumPy).

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Форма результата при broadcasting двух форм.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i + a.len() < n { 1 } else { a[i + a.len() - n] };
        let db = if i + b.len() < n { 1 } else { b[i + b.len() - n] };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            panic!("shapes {:?} and {:?} are not broadcastable", a, b)
        };
    }
    out
}

/// Для каждого плоского индекса результата формы `out` возвращает плоский
/// индекс в исходном тензоре формы `src` (с учётом broadcasting).
pub fn broadcast_index_map(src: &[usize], out: &[usize]) -> Vec<usize> {
    let nd = out.len();
    let n_out = numel(out);
    // страйды источника, выровненные по измерениям результата; 0 там, где идёт broadcast
    let mut strides = vec![0usize; nd];
    let mut acc = 1usize;
    for i in (0..src.len()).rev() {
        let od = nd - src.len() + i;
        strides[od] = if src[i] == 1 { 0 } else { acc };
        acc *= src[i];
    }
    let mut idx = vec![0usize; n_out];
    let mut counter = vec![0usize; nd];
    let mut cur = 0usize;
    for slot in idx.iter_mut() {
        *slot = cur;
        for d in (0..nd).rev() {
            counter[d] += 1;
            cur += strides[d];
            if counter[d] < out[d] {
                break;
            }
            cur -= strides[d] * out[d];
            counter[d] = 0;
        }
    }
    idx
}

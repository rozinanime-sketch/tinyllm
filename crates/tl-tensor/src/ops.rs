//! Операции над тензорами: прямой проход и правила обратного прохода.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::gemm::{gemm, gemm_batched};
use crate::par::par_rows;

/// Цель «не учитывать эту позицию» для [`Tensor::cross_entropy`].
pub const IGNORE: usize = usize::MAX;
use crate::shape::{broadcast_index_map, broadcast_shape, numel};
use crate::tensor::{Op, Tensor};

// ---------------------------------------------------------------------------
// broadcasting для бинарных операций
// ---------------------------------------------------------------------------

/// Как индекс элемента результата переводится в индекс входа при broadcasting.
enum Index {
    /// Формы совпадают.
    Same,
    /// Вход совпадает с хвостом формы результата (маска [T, T] при [B, H, T, T], gamma [D]):
    /// индекс входа идёт по кругу длины `len`.
    Tail(usize),
    /// Вход — это результат с последней осью 1 ([B, T, 1] при [B, T, D]):
    /// индекс входа растёт раз в `d` элементов.
    Row(usize),
    /// Общий случай: таблица индексов.
    Map(Vec<usize>),
}

impl Index {
    fn new(src: &[usize], out: &[usize]) -> Index {
        if src == out {
            return Index::Same;
        }
        let first = src.iter().position(|&d| d != 1).unwrap_or(src.len());
        let core = &src[first..];
        if out.ends_with(core) {
            return Index::Tail(numel(core));
        }
        let nd = out.len();
        if src.len() == nd && src[nd - 1] == 1 && src[..nd - 1] == out[..nd - 1] {
            return Index::Row(out[nd - 1]);
        }
        Index::Map(broadcast_index_map(src, out))
    }

    fn at(&self, i: usize) -> usize {
        match self {
            Index::Same => i,
            Index::Tail(len) => i % len,
            Index::Row(d) => i / d,
            Index::Map(m) => m[i],
        }
    }
}

/// Вызывает `f(i, ja, jb)` для каждого элемента результата: i — индекс в результате,
/// ja и jb — во входах. Частые сочетания идут простыми вложенными циклами без делений.
#[inline]
fn for_each_pair(ia: &Index, ib: &Index, n: usize, mut f: impl FnMut(usize, usize, usize)) {
    use Index::*;
    match (ia, ib) {
        (Same, Same) => (0..n).for_each(|i| f(i, i, i)),
        (Same, Tail(l)) => {
            for i0 in (0..n).step_by(*l) {
                (0..*l).for_each(|j| f(i0 + j, i0 + j, j));
            }
        }
        (Tail(l), Same) => {
            for i0 in (0..n).step_by(*l) {
                (0..*l).for_each(|j| f(i0 + j, j, i0 + j));
            }
        }
        (Same, Row(d)) => {
            for r in 0..n / d {
                (r * d..(r + 1) * d).for_each(|i| f(i, i, r));
            }
        }
        (Row(d), Same) => {
            for r in 0..n / d {
                (r * d..(r + 1) * d).for_each(|i| f(i, r, i));
            }
        }
        _ => (0..n).for_each(|i| f(i, ia.at(i), ib.at(i))),
    }
}

fn binary_forward(a: &Tensor, b: &Tensor, f: impl Fn(f32, f32) -> f32) -> (Vec<f32>, Vec<usize>) {
    let out_shape = broadcast_shape(a.shape(), b.shape());
    let (ia, ib) = (Index::new(a.shape(), &out_shape), Index::new(b.shape(), &out_shape));
    let ad = a.0.data.borrow();
    let bd = b.0.data.borrow();
    let n = numel(&out_shape);
    let mut out = vec![0.0f32; n];
    for_each_pair(&ia, &ib, n, |i, ja, jb| out[i] = f(ad[ja], bd[jb]));
    (out, out_shape)
}

/// Обратный проход бинарной поэлементной операции с broadcasting:
/// градиент «сворачивается» (суммируется) по растянутым осям.
fn binary_backward(
    a: &Tensor,
    b: &Tensor,
    g: &[f32],
    fa: impl Fn(f32, f32, f32) -> f32,
    fb: impl Fn(f32, f32, f32) -> f32,
) {
    let out_shape = broadcast_shape(a.shape(), b.shape());
    let (ia, ib) = (Index::new(a.shape(), &out_shape), Index::new(b.shape(), &out_shape));
    let ad = a.0.data.borrow();
    let bd = b.0.data.borrow();
    if a.requires_grad() {
        let mut ga = vec![0.0f32; a.numel()];
        for_each_pair(&ia, &ib, g.len(), |i, ja, jb| ga[ja] += fa(g[i], ad[ja], bd[jb]));
        a.accum_grad(&ga);
    }
    if b.requires_grad() {
        let mut gb = vec![0.0f32; b.numel()];
        for_each_pair(&ia, &ib, g.len(), |i, ja, jb| gb[jb] += fb(g[i], ad[ja], bd[jb]));
        b.accum_grad(&gb);
    }
}

/// Обратный проход поэлементной унарной операции: f(g, x, y) -> dx.
fn unary_backward(a: &Tensor, y: &[f32], g: &[f32], f: impl Fn(f32, f32, f32) -> f32) {
    if !a.requires_grad() {
        return;
    }
    let x = a.0.data.borrow();
    let ga: Vec<f32> = (0..g.len()).map(|i| f(g[i], x[i], y[i])).collect();
    a.accum_grad(&ga);
}

/// Транспонирование двух последних измерений плоского буфера формы `shape`.
fn transpose_last2(src: &[f32], shape: &[usize]) -> Vec<f32> {
    let nd = shape.len();
    let (r, c) = (shape[nd - 2], shape[nd - 1]);
    let batch = numel(&shape[..nd - 2]);
    let mut out = vec![0.0f32; src.len()];
    for b in 0..batch {
        let base = b * r * c;
        for i in 0..r {
            for j in 0..c {
                out[base + j * r + i] = src[base + i * c + j];
            }
        }
    }
    out
}

/// Перестановка осей плоского буфера: ось i результата — это ось perm[i] источника.
fn permute_data(src: &[f32], shape: &[usize], perm: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let nd = shape.len();
    let mut src_strides = vec![1usize; nd];
    for i in (0..nd.saturating_sub(1)).rev() {
        src_strides[i] = src_strides[i + 1] * shape[i + 1];
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    // при движении по результату шаг по оси i соответствует шагу по оси perm[i] источника
    let strides: Vec<usize> = perm.iter().map(|&p| src_strides[p]).collect();
    let mut out = Vec::with_capacity(src.len());
    let mut counter = vec![0usize; nd];
    let mut cur = 0usize;
    for _ in 0..src.len() {
        out.push(src[cur]);
        for d in (0..nd).rev() {
            counter[d] += 1;
            cur += strides[d];
            if counter[d] < out_shape[d] {
                break;
            }
            cur -= strides[d] * out_shape[d];
            counter[d] = 0;
        }
    }
    (out, out_shape)
}

// ---------------------------------------------------------------------------
// прямой проход
// ---------------------------------------------------------------------------

impl Tensor {
    fn unary(&self, f: impl Fn(f32) -> f32, op: Op) -> Tensor {
        if self.is_gpu() {
            let kind = match &op {
                Op::Neg(_) => tl_gpu::Unary::Neg,
                Op::MulScalar(_, s) => tl_gpu::Unary::MulScalar(*s),
                Op::Pow(_, p) => tl_gpu::Unary::Pow(*p),
                Op::Exp(_) => tl_gpu::Unary::Exp,
                Op::Log(_) => tl_gpu::Unary::Log,
                Op::Tanh(_) => tl_gpu::Unary::Tanh,
                Op::Relu(_) => tl_gpu::Unary::Relu,
                Op::Gelu(_) => tl_gpu::Unary::Gelu,
                Op::Silu(_) => tl_gpu::Unary::Silu,
                _ => unreachable!("add_scalar goes through add_scalar()"),
            };
            return crate::gpu::unary(self, kind, op);
        }
        let out: Vec<f32> = self.0.data.borrow().iter().map(|&x| f(x)).collect();
        Tensor::from_op(out, self.shape().to_vec(), op)
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        if crate::gpu::any(&[self, other]) {
            return crate::gpu::binary(self, other, tl_gpu::Binary::Add, Op::Add(self.clone(), other.clone()));
        }
        let (d, s) = binary_forward(self, other, |x, y| x + y);
        Tensor::from_op(d, s, Op::Add(self.clone(), other.clone()))
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        if crate::gpu::any(&[self, other]) {
            return crate::gpu::binary(self, other, tl_gpu::Binary::Sub, Op::Sub(self.clone(), other.clone()));
        }
        let (d, s) = binary_forward(self, other, |x, y| x - y);
        Tensor::from_op(d, s, Op::Sub(self.clone(), other.clone()))
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        if crate::gpu::any(&[self, other]) {
            return crate::gpu::binary(self, other, tl_gpu::Binary::Mul, Op::Mul(self.clone(), other.clone()));
        }
        let (d, s) = binary_forward(self, other, |x, y| x * y);
        Tensor::from_op(d, s, Op::Mul(self.clone(), other.clone()))
    }

    pub fn div(&self, other: &Tensor) -> Tensor {
        if crate::gpu::any(&[self, other]) {
            return crate::gpu::binary(self, other, tl_gpu::Binary::Div, Op::Div(self.clone(), other.clone()));
        }
        let (d, s) = binary_forward(self, other, |x, y| x / y);
        Tensor::from_op(d, s, Op::Div(self.clone(), other.clone()))
    }

    pub fn neg(&self) -> Tensor {
        self.unary(|x| -x, Op::Neg(self.clone()))
    }

    pub fn mul_scalar(&self, s: f32) -> Tensor {
        self.unary(move |x| x * s, Op::MulScalar(self.clone(), s))
    }

    pub fn add_scalar(&self, s: f32) -> Tensor {
        if self.is_gpu() {
            return crate::gpu::unary(self, tl_gpu::Unary::AddScalar(s), Op::AddScalar(self.clone()));
        }
        self.unary(move |x| x + s, Op::AddScalar(self.clone()))
    }

    pub fn powf(&self, p: f32) -> Tensor {
        self.unary(move |x| x.powf(p), Op::Pow(self.clone(), p))
    }

    pub fn sqrt(&self) -> Tensor {
        self.powf(0.5)
    }

    pub fn exp(&self) -> Tensor {
        self.unary(f32::exp, Op::Exp(self.clone()))
    }

    pub fn log(&self) -> Tensor {
        self.unary(f32::ln, Op::Log(self.clone()))
    }

    pub fn tanh(&self) -> Tensor {
        self.unary(f32::tanh, Op::Tanh(self.clone()))
    }

    /// Мягкое ограничение логитов: cap * tanh(self / cap) (Gemma 2 style logit soft-capping).
    pub fn soft_cap(&self, cap: f32) -> Tensor {
        if cap <= 0.0 {
            return self.clone();
        }
        self.mul_scalar(1.0 / cap).tanh().mul_scalar(cap)
    }

    pub fn relu(&self) -> Tensor {
        self.unary(|x| if x > 0.0 { x } else { 0.0 }, Op::Relu(self.clone()))
    }

    /// GELU (приближение через tanh, как в GPT-2).
    pub fn gelu(&self) -> Tensor {
        self.unary(gelu_fwd, Op::Gelu(self.clone()))
    }

    /// SiLU (она же swish): x · sigmoid(x). Используется в SwiGLU.
    pub fn silu(&self) -> Tensor {
        self.unary(|x| x * sigmoid(x), Op::Silu(self.clone()))
    }

    /// Умножение матриц. Формы: [.., m, k] × [k, n] или [B.., m, k] × [B.., k, n].
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (sa, sb) = (self.shape(), other.shape());
        assert!(sa.len() >= 2 && sb.len() >= 2, "matmul needs at least 2D tensors");
        let (na, nb) = (sa.len(), sb.len());
        let (m, k) = (sa[na - 2], sa[na - 1]);
        let (kb, n) = (sb[nb - 2], sb[nb - 1]);
        assert_eq!(k, kb, "matmul inner dims differ: {:?} x {:?}", sa, sb);
        let batch = numel(&sa[..na - 2]);
        let b_batch = numel(&sb[..nb - 2]);
        assert!(
            b_batch == 1 || sb[..nb - 2] == sa[..na - 2],
            "matmul batch dims mismatch: {:?} x {:?}",
            sa,
            sb
        );

        let mut shape = sa[..na - 2].to_vec();
        shape.extend([m, n]);
        if crate::gpu::any(&[self, other]) {
            return crate::gpu::matmul(self, other, shape);
        }
        let mut out = vec![0.0f32; batch * m * n];
        {
            let ad = self.0.data.borrow();
            let bd = other.0.data.borrow();
            if b_batch == 1 {
                // B общая (веса слоя): весь батч — одна большая матрица [batch·m, k]
                gemm(&ad, false, &bd, false, &mut out, batch * m, k, n);
            } else {
                gemm_batched(&ad, false, &bd, false, &mut out, batch, m, k, n);
            }
        }
        Tensor::from_op(out, shape, Op::MatMul(self.clone(), other.clone()))
    }

    /// Транспонирование двух последних измерений.
    /// self · otherᵀ (транспонируются две последние оси `other`). На видеокарте — без копии
    /// otherᵀ: при генерации так не переписывается на каждом шаге весь кэш ключей.
    /// Градиента нет: с ним — обычные `matmul` и `transpose`.
    pub fn matmul_t(&self, other: &Tensor) -> Tensor {
        let grad = !crate::tensor::grad_disabled() && (self.requires_grad() || other.requires_grad());
        if grad || !crate::gpu::any(&[self, other]) {
            return self.matmul(&other.transpose());
        }
        let (na, nb) = (self.ndim(), other.ndim());
        assert!(na >= 2 && nb >= 2, "matmul_t needs at least 2D");
        let (k, kb) = (self.shape()[na - 1], other.shape()[nb - 1]);
        assert_eq!(k, kb, "matmul_t: inner dims {k} and {kb} differ");
        let batch_a = &self.shape()[..na - 2];
        let batch_b = &other.shape()[..nb - 2];
        assert!(batch_b.iter().product::<usize>() == 1 || batch_a == batch_b, "matmul_t: batch dims {batch_a:?} and {batch_b:?}");
        let mut shape = batch_a.to_vec();
        shape.extend([self.shape()[na - 2], other.shape()[nb - 2]]);
        crate::gpu::matmul_t(self, other, shape)
    }

    pub fn transpose(&self) -> Tensor {
        assert!(self.ndim() >= 2, "transpose needs at least 2D");
        let mut shape = self.shape().to_vec();
        let nd = shape.len();
        shape.swap(nd - 2, nd - 1);
        if self.is_gpu() {
            return crate::gpu::transpose(self, shape);
        }
        let data = transpose_last2(&self.0.data.borrow(), self.shape());
        Tensor::from_op(data, shape, Op::Transpose(self.clone()))
    }

    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            numel(shape),
            self.numel(),
            "cannot reshape {:?} into {:?}",
            self.shape(),
            shape
        );
        if self.is_gpu() {
            return crate::gpu::reshape(self, shape.to_vec());
        }
        Tensor::from_op(self.to_vec(), shape.to_vec(), Op::Reshape(self.clone()))
    }

    /// Перестановка осей, как `permute` в PyTorch: `x.permute(&[0, 2, 1, 3])`
    /// превращает [B, T, H, D] в [B, H, T, D].
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        let nd = self.ndim();
        let mut seen = vec![false; nd];
        assert!(
            perm.len() == nd && perm.iter().all(|&p| p < nd && !std::mem::replace(&mut seen[p], true)),
            "permute {:?} is not a permutation of {} axes",
            perm,
            nd
        );
        if self.is_gpu() {
            let shape = perm.iter().map(|&p| self.shape()[p]).collect();
            return crate::gpu::permute(self, perm, shape, Op::Permute(self.clone(), perm.to_vec()));
        }
        let (data, shape) = permute_data(&self.0.data.borrow(), self.shape(), perm);
        Tensor::from_op(data, shape, Op::Permute(self.clone(), perm.to_vec()))
    }

    /// Сумма всех элементов (результат формы [1]).
    pub fn sum(&self) -> Tensor {
        if self.is_gpu() {
            return crate::gpu::sum_rows(self, self.numel(), vec![1], Op::Sum(self.clone()));
        }
        let s: f32 = self.0.data.borrow().iter().sum();
        Tensor::from_op(vec![s], vec![1], Op::Sum(self.clone()))
    }

    pub fn mean(&self) -> Tensor {
        self.sum().mul_scalar(1.0 / self.numel() as f32)
    }

    /// Сумма по последнему измерению, ось сохраняется: [.., d] -> [.., 1].
    pub fn sum_last(&self) -> Tensor {
        let d = *self.shape().last().expect("sum_last on a 0-dim tensor");
        if d == 0 {
            // Пустое последнее измерение: сумма по нему — нули, а делить numel на d нельзя.
            let mut shape = self.shape().to_vec();
            *shape.last_mut().unwrap() = 1;
            let rows: usize = shape.iter().product();
            return Tensor::from_vec(vec![0.0; rows], &shape);
        }
        if self.is_gpu() {
            let mut shape = self.shape().to_vec();
            *shape.last_mut().unwrap() = 1;
            return crate::gpu::sum_rows(self, d, shape, Op::SumLast(self.clone()));
        }
        let rows = self.numel() / d;
        let data = self.0.data.borrow();
        let out: Vec<f32> = (0..rows).map(|r| data[r * d..(r + 1) * d].iter().sum()).collect();
        let mut shape = self.shape().to_vec();
        *shape.last_mut().unwrap() = 1;
        Tensor::from_op(out, shape, Op::SumLast(self.clone()))
    }

    pub fn mean_last(&self) -> Tensor {
        let d = *self.shape().last().unwrap();
        self.sum_last().mul_scalar(1.0 / d as f32)
    }

    /// Softmax по последнему измерению (численно устойчивый).
    pub fn softmax(&self) -> Tensor {
        let d = *self.shape().last().expect("softmax on a 0-dim tensor");
        if self.is_gpu() {
            return crate::gpu::softmax(self);
        }
        let data = self.0.data.borrow();
        let mut out = vec![0.0f32; data.len()];
        let src: &[f32] = &data; // в потоки передаём срез, а не стража RefCell
        par_rows(&mut out, d, d, |r, orow| {
            let row = &src[r * d..(r + 1) * d];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (o, &x) in orow.iter_mut().zip(row) {
                *o = (x - max).exp();
                sum += *o;
            }
            for o in orow.iter_mut() {
                *o /= sum;
            }
        });
        drop(data);
        Tensor::from_op(out, self.shape().to_vec(), Op::Softmax(self.clone()))
    }

    /// Внимание за один проход: softmax(scale · x) по последней оси, где строка i видит
    /// только столбцы 0..=i (причинная маска). `self` — [.., T, T].
    /// То же, что `(x · scale + mask).softmax()`, но без двух промежуточных тензоров [.., T, T].
    pub fn causal_softmax(&self, scale: f32) -> Tensor {
        let nd = self.ndim();
        assert!(nd >= 2 && self.shape()[nd - 1] == self.shape()[nd - 2], "causal_softmax needs [.., T, T], got {:?}", self.shape());
        if self.is_gpu() {
            return crate::gpu::causal_softmax(self, scale);
        }
        let t = self.shape()[nd - 1];
        let data = self.0.data.borrow();
        let mut out = vec![0.0f32; data.len()];
        let src: &[f32] = &data;
        par_rows(&mut out, t, t, |r, orow| {
            let seen = r % t + 1;
            let row = &src[r * t..r * t + seen];
            let max = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x * scale));
            let mut sum = 0.0f32;
            for (o, &x) in orow.iter_mut().zip(row) {
                *o = (x * scale - max).exp();
                sum += *o;
            }
            for o in orow[..seen].iter_mut() {
                *o /= sum;
            }
        });
        drop(data);
        Tensor::from_op(out, self.shape().to_vec(), Op::CausalSoftmax(self.clone(), scale))
    }

    /// Средняя кросс-энтропия. `self` — логиты формы [N, V], `targets` — N индексов классов.
    /// Позиции с целью [`IGNORE`] не учитываются (например, вопрос при обучении на ответах).
    pub fn cross_entropy(&self, targets: &[usize]) -> Tensor {
        assert_eq!(self.ndim(), 2, "cross_entropy expects logits of shape [N, V]");
        let (n, v) = (self.shape()[0], self.shape()[1]);
        assert_eq!(targets.len(), n, "targets length must equal N");
        if let Some(&t) = targets.iter().find(|&&t| t >= v && t != IGNORE) {
            panic!("target {t} out of range for {v} classes");
        }
        if self.is_gpu() {
            return crate::gpu::cross_entropy(self, targets);
        }
        let counted = targets.iter().filter(|&&t| t != IGNORE).count();
        let data = self.0.data.borrow();
        // log-sum-exp каждой строки (по одному числу на строку, поэтому row = 1)
        let mut lse = vec![0.0f32; n];
        let src: &[f32] = &data;
        par_rows(&mut lse, 1, v, |r, out| {
            if targets[r] == IGNORE {
                return;
            }
            let row = &src[r * v..(r + 1) * v];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            out[0] = max + row.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
        });
        let total: f32 = targets
            .iter()
            .enumerate()
            .filter(|(_, &t)| t != IGNORE)
            .map(|(r, &t)| lse[r] - data[r * v + t])
            .sum();
        drop(data);
        Tensor::from_op(
            vec![total / counted.max(1) as f32],
            vec![1],
            Op::CrossEntropy(self.clone(), targets.to_vec(), Tensor::from_vec(lse, &[n])),
        )
    }

    /// Таблица эмбеддингов: `self` — веса [V, D], результат — [ids.len(), D].
    pub fn embedding(&self, ids: &[usize]) -> Tensor {
        assert_eq!(self.ndim(), 2, "embedding weight must be [V, D]");
        let (v, d) = (self.shape()[0], self.shape()[1]);
        if let Some(&id) = ids.iter().find(|&&id| id >= v) {
            panic!("token id {id} out of range for vocab {v}");
        }
        if self.is_gpu() {
            return crate::gpu::embedding(self, ids);
        }
        let data = self.0.data.borrow();
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            assert!(id < v, "token id {} out of range for vocab {}", id, v);
            out.extend_from_slice(&data[id * d..(id + 1) * d]);
        }
        drop(data);
        Tensor::from_op(out, vec![ids.len(), d], Op::Embedding(self.clone(), ids.to_vec()))
    }

    /// Смесь «словарь + копирование» одной операцией: self — логиты словаря [.., V],
    /// `gate` — [.., 1] до сигмоиды, `copy` — вероятности копирования [.., V].
    /// Результат log(g · softmax(self) + (1 − g) · copy + eps), g = σ(gate).
    /// По отдельным операциям это пять проходов по [.., V] вперёд и столько же назад.
    pub fn pointer_mix(&self, gate: &Tensor, copy: &Tensor, eps: f32) -> Tensor {
        let v = *self.shape().last().expect("pointer_mix needs logits");
        assert_eq!(copy.shape(), self.shape(), "pointer_mix: copy must have the shape of logits");
        assert_eq!(gate.numel() * v, self.numel(), "pointer_mix: gate must be [.., 1]");
        if crate::gpu::any(&[self, gate, copy]) {
            return crate::gpu::pointer_mix(self, gate, copy, eps);
        }
        let (z, gs, c) = (self.0.data.borrow(), gate.0.data.borrow(), copy.0.data.borrow());
        let (z, gs, c): (&[f32], &[f32], &[f32]) = (&z, &gs, &c);
        let mut out = vec![0.0f32; self.numel()];
        par_rows(&mut out, v, v, |r, row| {
            let (zr, cr) = (&z[r * v..(r + 1) * v], &c[r * v..(r + 1) * v]);
            let g = sigmoid(gs[r]);
            let max = zr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = zr.iter().map(|&x| (x - max).exp()).sum();
            for ((o, &x), &cp) in row.iter_mut().zip(zr).zip(cr) {
                *o = (g * (x - max).exp() / sum + (1.0 - g) * cp + eps).ln();
            }
        });
        Tensor::from_op(out, self.shape().to_vec(), Op::PointerMix(self.clone(), gate.clone(), copy.clone(), eps))
    }

    /// Внимание одного нового токена на строку по KV-кэшу, без градиента: self — запросы
    /// [B, H_q, 1, D], `k` и `v` — кэш [B, H_kv, T, D]; строка b видит позиции 0..=pos[b].
    /// Результат [B, H_q, 1, D] = softmax(scale · q · kᵀ) · v по видимым позициям.
    /// Поддерживает как MHA (H_q == H_kv), так и GQA (H_q % H_kv == 0).
    pub fn attn_decode(&self, k: &Tensor, v: &Tensor, pos: &[usize], scale: f32) -> Tensor {
        let ks = k.shape();
        assert!(ks.len() == 4 && v.shape() == ks, "attn_decode: cache must be [B, H_kv, T, D]");
        let (b, h_kv, t, d) = (ks[0], ks[1], ks[2], ks[3]);
        let qs = self.shape();
        assert!(qs.len() == 4 && qs[0] == b && qs[2] == 1 && qs[3] == d, "attn_decode: queries must be [B, H_q, 1, D]");
        let h_q = qs[1];
        assert!(h_q.is_multiple_of(h_kv), "h_q {h_q} must be a multiple of h_kv {h_kv}");
        let groups = h_q / h_kv;
        assert_eq!(pos.len(), b, "attn_decode: one position per row");
        assert!(pos.iter().all(|&p| p < t), "attn_decode: position out of the cache");
        if crate::gpu::any(&[self, k, v]) {
            return crate::gpu::attn_decode(self, k, v, pos, scale);
        }
        let (q, kd, vd) = (self.data(), k.data(), v.data());
        let mut out = vec![0.0f32; b * h_q * d];
        for row in 0..b * h_q {
            let bi = row / h_q;
            let hi = row % h_q;
            let hkv_i = hi / groups;
            let n = pos[bi] + 1;
            let (qr, base) = (&q[row * d..(row + 1) * d], (bi * h_kv + hkv_i) * t * d);
            let mut sc: Vec<f32> = (0..n)
                .map(|j| qr.iter().zip(&kd[base + j * d..base + (j + 1) * d]).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            let o = &mut out[row * d..(row + 1) * d];
            for (j, &p) in sc.iter().enumerate() {
                for (oc, &vc) in o.iter_mut().zip(&vd[base + j * d..base + (j + 1) * d]) {
                    *oc += p * vc;
                }
            }
            o.iter_mut().for_each(|x| *x /= sum);
        }
        Tensor::from_vec(out, &[b, h_q, 1, d])
    }

    /// Causal FlashAttention: причинное внимание онлайн-софтмаксом без материализации
    /// матрицы [T, T] в глобальной памяти (O(1) доп. памяти по T).
    /// Поддерживает как MHA (H_q == H_kv), так и GQA (H_q % H_kv == 0).
    /// q [B, H_q, T, D], k [B, H_kv, T, D], v [B, H_kv, T, D] -> [B, H_q, T, D].
    pub fn flash_attn_causal(&self, k: &Tensor, v: &Tensor, scale: f32) -> Tensor {
        let qs = self.shape();
        let ks = k.shape();
        let vs = v.shape();
        assert!(qs.len() == 4 && ks.len() == 4 && vs.len() == 4, "flash_attn_causal: 4D tensors needed [B, H, T, D]");
        let (b, h_q, t, d) = (qs[0], qs[1], qs[2], qs[3]);
        let h_kv = ks[1];
        assert_eq!(ks[0], b);
        assert_eq!(ks[2], t);
        assert_eq!(ks[3], d);
        assert_eq!(vs, ks);
        assert!(h_q.is_multiple_of(h_kv), "h_q {h_q} must be multiple of h_kv {h_kv}");
        let groups = h_q / h_kv;

        if crate::gpu::any(&[self, k, v]) {
            return crate::gpu::flash_attn_causal(self, k, v, scale);
        }

        let q_data = self.data();
        let k_data = k.data();
        let v_data = v.data();

        let mut out = vec![0.0f32; b * h_q * t * d];
        let total_heads = b * h_q;
        let mut o = vec![0.0f32; d];

        for bh in 0..total_heads {
            let bi = bh / h_q;
            let hq = bh % h_q;
            let hkv = hq / groups;
            let k_base = (bi * h_kv + hkv) * t * d;

            for i in 0..t {
                let n = i + 1;
                let q_offset = (bh * t + i) * d;
                let q_vec = &q_data[q_offset..q_offset + d];
                let out_offset = (bh * t + i) * d;

                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                o.fill(0.0);

                // Tiled online softmax over blocks of size 64 (zero heap allocations)
                const BLOCK_SIZE: usize = 64;
                for chunk_start in (0..n).step_by(BLOCK_SIZE) {
                    let chunk_end = (chunk_start + BLOCK_SIZE).min(n);
                    let mut tile_m = f32::NEG_INFINITY;
                    let mut scores = [0.0f32; BLOCK_SIZE];

                    for j in chunk_start..chunk_end {
                        let kj = &k_data[k_base + j * d..k_base + (j + 1) * d];
                        let s = q_vec.iter().zip(kj).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        scores[j - chunk_start] = s;
                        if s > tile_m {
                            tile_m = s;
                        }
                    }

                    if tile_m > m {
                        let alpha = (m - tile_m).exp();
                        m = tile_m;
                        l *= alpha;
                        for x in o.iter_mut() {
                            *x *= alpha;
                        }
                    }

                    for j in chunk_start..chunk_end {
                        let p = (scores[j - chunk_start] - m).exp();
                        l += p;
                        let vj = &v_data[k_base + j * d..k_base + (j + 1) * d];
                        for k in 0..d {
                            o[k] += p * vj[k];
                        }
                    }
                }

                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                let out_head = &mut out[out_offset..out_offset + d];
                for k in 0..d {
                    out_head[k] = o[k] * inv_l;
                }
            }
        }

        Tensor::from_op(
            out,
            vec![b, h_q, t, d],
            Op::FlashAttnCausal(self.clone(), k.clone(), v.clone(), scale),
        )
    }

    /// Повторение KV-голов по оси 1: self [B, H_kv, T, D] -> [B, H_kv * groups, T, D].
    /// Используется в Grouped-Query Attention (GQA), когда H_q > H_kv.
    pub fn repeat_kv(&self, groups: usize) -> Tensor {
        if groups == 1 {
            return self.clone();
        }
        assert!(groups > 0, "repeat_kv: groups must be > 0");
        let s = self.shape();
        assert_eq!(s.len(), 4, "repeat_kv expects [B, H_kv, T, D]");
        let (b, h_kv, t, d) = (s[0], s[1], s[2], s[3]);
        let out_shape = vec![b, h_kv * groups, t, d];
        if self.is_gpu() {
            return crate::gpu::repeat_kv(self, groups);
        }
        let block = t * d;
        let mut out = vec![0.0f32; b * h_kv * groups * block];
        let src = self.data();
        for bi in 0..b {
            for hi in 0..h_kv {
                let src_offset = (bi * h_kv + hi) * block;
                let slice = &src[src_offset..src_offset + block];
                for gi in 0..groups {
                    let dst_offset = ((bi * h_kv + hi) * groups + gi) * block;
                    out[dst_offset..dst_offset + block].copy_from_slice(slice);
                }
            }
        }
        Tensor::from_op(out, out_shape, Op::RepeatKv(self.clone(), groups))
    }

    /// Запись на место, без градиента (для KV-кэша при генерации): для каждого i
    /// self[rows[i], :, starts[i] + j, :] = src[i, :, j, :], где self [N, H, T, D], src [n, H, t, D].
    pub fn write_rows(&self, src: &Tensor, rows: &[usize], starts: &[usize]) {
        assert!(self.ndim() == 4 && src.ndim() == 4, "write_rows needs [N, H, T, D] tensors");
        let (n, h, t, d) = (src.shape()[0], src.shape()[1], src.shape()[2], src.shape()[3]);
        let (nn, dst_t) = (self.shape()[0], self.shape()[2]);
        assert!(self.shape()[1] == h && self.shape()[3] == d, "write_rows: {:?} into {:?}", src.shape(), self.shape());
        assert!(rows.len() == n && starts.len() == n, "write_rows: {n} rows of src, {} positions", rows.len());
        assert!(rows.iter().zip(starts).all(|(&r, &s)| r < nn && s + t <= dst_t), "write_rows: position out of range");
        assert!(!self.requires_grad(), "write_rows changes the tensor in place: not for tensors with gradients");
        if self.is_gpu() {
            return crate::gpu::write_rows(self, src, rows, starts);
        }
        let s = src.data();
        let mut dst = self.0.data.borrow_mut();
        for i in 0..n {
            for hh in 0..h {
                let from = ((i * h + hh) * t) * d;
                let to = ((rows[i] * h + hh) * dst_t + starts[i]) * d;
                dst[to..to + t * d].copy_from_slice(&s[from..from + t * d]);
            }
        }
        // загруженная копия устарела
        *self.0.gpu.borrow_mut() = None;
    }

    /// Выделяет непрерывный срез строк `start..start + len` по первой размерности.
    /// Результат имеет форму `[len, ...]`.
    pub fn slice_rows(&self, start: usize, len: usize) -> Tensor {
        let n = self.shape()[0];
        assert!(start + len <= n, "slice_rows: start {start} + len {len} > n {n}");
        let mut new_shape = self.shape().to_vec();
        new_shape[0] = len;
        if n == 0 {
            // Срез пустого тензора: делить numel на n нельзя, результат пуст.
            return Tensor::from_vec(Vec::new(), &new_shape);
        }
        let row_size = self.numel() / n;

        let data = self.data();
        let s = start * row_size;
        let e = (start + len) * row_size;
        let slice = data[s..e].to_vec();
        drop(data);

        if self.is_gpu() {
            Tensor::from_gpu_op(
                crate::gpu::upload(&slice),
                new_shape,
                Op::SliceRows(self.clone(), start, len),
            )
        } else {
            Tensor::from_op(
                slice,
                new_shape,
                Op::SliceRows(self.clone(), start, len),
            )
        }
    }

    /// Раскладывает веса позиций по токенам: self [B, T, S], `ids` — B·S токенов,
    /// результат [B, T, V], где out[b, t, ids[b, s]] += self[b, t, s].
    /// То же, что `self · onehot(ids)`, но за B·T·S операций вместо B·T·S·V.
    pub fn scatter_cols(&self, ids: &[usize], v: usize) -> Tensor {
        assert_eq!(self.ndim(), 3, "scatter_cols needs [B, T, S]");
        let (b, t, s) = (self.shape()[0], self.shape()[1], self.shape()[2]);
        assert_eq!(ids.len(), b * s, "scatter_cols: {} ids for [{b}, {t}, {s}]", ids.len());
        assert!(ids.iter().all(|&id| id < v), "scatter_cols: token id out of range for vocab {v}");
        if self.is_gpu() {
            return crate::gpu::scatter_cols(self, ids, v);
        }
        let data = self.0.data.borrow();
        let mut out = vec![0.0f32; b * t * v];
        for bi in 0..b {
            let cols = &ids[bi * s..(bi + 1) * s];
            for ti in 0..t {
                let row = (bi * t + ti) * s;
                let dst = &mut out[(bi * t + ti) * v..(bi * t + ti + 1) * v];
                for (&id, &a) in cols.iter().zip(&data[row..row + s]) {
                    dst[id] += a;
                }
            }
        }
        drop(data);
        Tensor::from_op(out, vec![b, t, v], Op::ScatterCols(self.clone(), ids.to_vec()))
    }
}

// ---------------------------------------------------------------------------
// слитые операции: RMSNorm, RoPE, SwiGLU
// ---------------------------------------------------------------------------

impl Tensor {
    /// RMSNorm одной операцией: x [.., D] / √(mean(x²) + eps) · γ [D]. По отдельным операциям
    /// это шесть проходов вперёд, столько же назад и три сохранённые копии [.., D].
    pub fn rms_norm(&self, gamma: &Tensor, eps: f32) -> Tensor {
        let d = *self.shape().last().expect("rms_norm needs [.., D]");
        assert_eq!(gamma.shape(), [d], "rms_norm: gamma must be [{d}]");
        if d == 0 {
            // Нормировать нечего: результат той же формы, без деления на d.
            return Tensor::from_vec(Vec::new(), self.shape());
        }
        let rows = self.numel() / d;
        if crate::gpu::any(&[self, gamma]) {
            return crate::gpu::rms_norm(self, gamma, eps);
        }
        let (x, w) = (self.data(), gamma.data());
        let inv: Vec<f32> = (0..rows)
            .map(|r| {
                let ss: f32 = x[r * d..(r + 1) * d].iter().map(|v| v * v).sum();
                1.0 / (ss / d as f32 + eps).sqrt()
            })
            .collect();
        let mut out = vec![0.0f32; x.len()];
        for r in 0..rows {
            for j in 0..d {
                out[r * d + j] = x[r * d + j] * inv[r] * w[j];
            }
        }
        drop((x, w));
        let inv = Tensor::from_vec(inv, &[rows]);
        Tensor::from_op(out, self.shape().to_vec(), Op::RmsNorm(self.clone(), gamma.clone(), inv))
    }

    /// RoPE по последней оси (длина D, чётная): x · cos + rotate_half(x) · sin, где
    /// rotate_half([x1, x2]) = [−x2, x1]. Таблицы `cos` и `sin` — хвост формы x ([T, D] для
    /// [B, H, T, D]) или вся форма; градиента у них нет. Вместо умножения на матрицу поворота.
    pub fn rope(&self, cos: &Tensor, sin: &Tensor) -> Tensor {
        let d = *self.shape().last().expect("rope needs [.., D]");
        let cn = cos.numel();
        assert!(d.is_multiple_of(2) && cos.shape() == sin.shape() && self.numel().is_multiple_of(cn) && cn.is_multiple_of(d), "rope: bad shapes");
        if crate::gpu::any(&[self, cos, sin]) {
            return crate::gpu::rope(self, cos, sin);
        }
        let out = rope_cpu(&self.data(), &cos.data(), &sin.data(), d, false);
        Tensor::from_op(out, self.shape().to_vec(), Op::Rope(self.clone(), cos.clone(), sin.clone(), false))
    }

    /// RoPE с перестановкой голов: self [B, T, H, D] (выход проекции, разрезанный на головы),
    /// результат [B, H, T, D] — то же, что `permute([0, 2, 1, 3]).rope(cos, sin)`, но без
    /// отдельной перестановки вперёд и назад. Таблицы [T, D].
    pub fn rope_heads(&self, cos: &Tensor, sin: &Tensor) -> Tensor {
        let s = self.shape();
        assert_eq!(s.len(), 4, "rope_heads needs [B, T, H, D]");
        let (b, t, h, d) = (s[0], s[1], s[2], s[3]);
        assert!(cos.shape() == [t, d] && sin.shape() == [t, d], "rope_heads: tables must be [T, D]");
        if crate::gpu::any(&[self, cos, sin]) {
            return crate::gpu::rope_heads(self, cos, sin);
        }
        let x = self.permute(&[0, 2, 1, 3]);
        let out = rope_cpu(&x.data(), &cos.data(), &sin.data(), d, false);
        Tensor::from_op(out, vec![b, h, t, d], Op::Rope(self.clone(), cos.clone(), sin.clone(), true))
    }

    /// silu(self) · b одной операцией (SwiGLU): silu(a) не хранится отдельно.
    pub fn silu_mul(&self, b: &Tensor) -> Tensor {
        assert_eq!(self.shape(), b.shape(), "silu_mul: shapes differ");
        if crate::gpu::any(&[self, b]) {
            return crate::gpu::silu_mul(self, b);
        }
        let out: Vec<f32> = self.data().iter().zip(b.data().iter()).map(|(&a, &bv)| a * sigmoid(a) * bv).collect();
        Tensor::from_op(out, self.shape().to_vec(), Op::SiluMul(self.clone(), b.clone()))
    }
}

/// RoPE на процессоре; `back` — градиент (x — это g): g · cos + rotate_halfᵀ(g · sin).
fn rope_cpu(x: &[f32], cos: &[f32], sin: &[f32], d: usize, back: bool) -> Vec<f32> {
    let (h, cn) = (d / 2, cos.len());
    (0..x.len())
        .map(|i| {
            let j = i % d;
            let rot = if !back {
                (if j < h { -x[i + h] } else { x[i - h] }) * sin[i % cn]
            } else if j < h {
                x[i + h] * sin[(i + h) % cn]
            } else {
                -x[i - h] * sin[(i - h) % cn]
            };
            x[i] * cos[i % cn] + rot
        })
        .collect()
}

// ---------------------------------------------------------------------------
// GELU
// ---------------------------------------------------------------------------

const GELU_C: f32 = 0.797_884_6; // sqrt(2 / pi)
const GELU_A: f32 = 0.044_715;

fn gelu_fwd(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_C * (x + GELU_A * x * x * x)).tanh())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn gelu_grad(x: f32) -> f32 {
    let u = GELU_C * (x + GELU_A * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
}

// ---------------------------------------------------------------------------
// обратный проход
// ---------------------------------------------------------------------------

impl Tensor {
    pub(crate) fn backward_step(&self) {
        if self.is_gpu() {
            return crate::gpu::backward_step(self);
        }
        let gb = self.0.grad.borrow();
        let g: &[f32] = match gb.as_ref() {
            Some(g) => g,
            None => return,
        };
        let y = self.0.data.borrow();

        match &self.0.op {
            Op::Leaf => {}
            Op::Add(a, b) => binary_backward(a, b, g, |g, _, _| g, |g, _, _| g),
            Op::Sub(a, b) => binary_backward(a, b, g, |g, _, _| g, |g, _, _| -g),
            Op::Mul(a, b) => binary_backward(a, b, g, |g, _, bv| g * bv, |g, av, _| g * av),
            Op::Div(a, b) => binary_backward(
                a,
                b,
                g,
                |g, _, bv| g / bv,
                |g, av, bv| -g * av / (bv * bv),
            ),
            Op::Neg(a) => unary_backward(a, &y, g, |g, _, _| -g),
            Op::MulScalar(a, s) => {
                let s = *s;
                unary_backward(a, &y, g, move |g, _, _| g * s)
            }
            Op::AddScalar(a) => unary_backward(a, &y, g, |g, _, _| g),
            Op::Pow(a, p) => {
                let p = *p;
                unary_backward(a, &y, g, move |g, x, _| g * p * x.powf(p - 1.0))
            }
            Op::Exp(a) => unary_backward(a, &y, g, |g, _, y| g * y),
            Op::Log(a) => unary_backward(a, &y, g, |g, x, _| g / x),
            Op::Tanh(a) => unary_backward(a, &y, g, |g, _, y| g * (1.0 - y * y)),
            Op::Relu(a) => unary_backward(a, &y, g, |g, x, _| if x > 0.0 { g } else { 0.0 }),
            Op::Gelu(a) => unary_backward(a, &y, g, |g, x, _| g * gelu_grad(x)),
            Op::Silu(a) => unary_backward(a, &y, g, |g, x, _| {
                let s = sigmoid(x);
                g * s * (1.0 + x * (1.0 - s))
            }),

            Op::MatMul(a, b) => {
                let (sa, sb) = (a.shape(), b.shape());
                let (na, nb) = (sa.len(), sb.len());
                let (m, k) = (sa[na - 2], sa[na - 1]);
                let n = sb[nb - 1];
                let batch = numel(&sa[..na - 2]);
                let b_batch = numel(&sb[..nb - 2]);
                let ad = a.0.data.borrow();
                let bd = b.0.data.borrow();
                if a.requires_grad() {
                    // dA = dC · Bᵀ
                    let mut ga = vec![0.0f32; a.numel()];
                    if b_batch == 1 {
                        gemm(g, false, &bd, true, &mut ga, batch * m, n, k);
                    } else {
                        gemm_batched(g, false, &bd, true, &mut ga, batch, m, n, k);
                    }
                    a.accum_grad(&ga);
                }
                if b.requires_grad() {
                    // dB = Aᵀ · dC. Если B общая для батча, её градиент — сумма по батчу,
                    // и это ровно одно умножение склеенной [batch·m, k]ᵀ на [batch·m, n].
                    let mut gbuf = vec![0.0f32; b.numel()];
                    if b_batch == 1 {
                        gemm(&ad, true, g, false, &mut gbuf, k, batch * m, n);
                    } else {
                        gemm_batched(&ad, true, g, false, &mut gbuf, batch, k, m, n);
                    }
                    b.accum_grad(&gbuf);
                }
            }

            Op::Transpose(a) => {
                if a.requires_grad() {
                    a.accum_grad(&transpose_last2(g, self.shape()));
                }
            }
            Op::Reshape(a) => a.accum_grad(g),
            Op::Permute(a, perm) => {
                if a.requires_grad() {
                    // градиент переставляем обратной перестановкой
                    let mut inv = vec![0usize; perm.len()];
                    for (i, &p) in perm.iter().enumerate() {
                        inv[p] = i;
                    }
                    a.accum_grad(&permute_data(g, self.shape(), &inv).0);
                }
            }
            Op::Sum(a) => {
                if a.requires_grad() {
                    a.accum_grad(&vec![g[0]; a.numel()]);
                }
            }
            Op::SumLast(a) => {
                if a.requires_grad() {
                    let d = *a.shape().last().unwrap();
                    let mut ga = vec![0.0f32; a.numel()];
                    for (r, row) in ga.chunks_mut(d).enumerate() {
                        row.fill(g[r]);
                    }
                    a.accum_grad(&ga);
                }
            }
            Op::Softmax(a) => {
                if a.requires_grad() {
                    let d = *a.shape().last().unwrap();
                    let mut ga = vec![0.0f32; a.numel()];
                    let ys: &[f32] = &y;
                    par_rows(&mut ga, d, d, |r, orow| {
                        let (grow, yrow) = (&g[r * d..(r + 1) * d], &ys[r * d..(r + 1) * d]);
                        let dot: f32 = grow.iter().zip(yrow).map(|(a, b)| a * b).sum();
                        for j in 0..d {
                            orow[j] = yrow[j] * (grow[j] - dot);
                        }
                    });
                    a.accum_grad(&ga);
                }
            }
            Op::RmsNorm(xt, wt, invt) => {
                let d = *xt.shape().last().unwrap();
                let rows = xt.numel() / d;
                let (x, w, inv) = (xt.data(), wt.data(), invt.data());
                if xt.requires_grad() {
                    let mut dx = vec![0.0f32; x.len()];
                    for r in 0..rows {
                        let o = r * d;
                        let dot: f32 = (0..d).map(|j| g[o + j] * w[j] * x[o + j] * inv[r]).sum::<f32>() / d as f32;
                        for j in 0..d {
                            dx[o + j] = inv[r] * (g[o + j] * w[j] - x[o + j] * inv[r] * dot);
                        }
                    }
                    xt.accum_grad(&dx);
                }
                if wt.requires_grad() {
                    let mut dw = vec![0.0f32; d];
                    for r in 0..rows {
                        for j in 0..d {
                            dw[j] += g[r * d + j] * x[r * d + j] * inv[r];
                        }
                    }
                    wt.accum_grad(&dw);
                }
            }
            Op::Rope(xt, ct, st, heads) => {
                if xt.requires_grad() {
                    let d = *xt.shape().last().unwrap();
                    let dx = rope_cpu(g, &ct.data(), &st.data(), d, true);
                    if *heads {
                        // dx в раскладке выхода [B, H, T, D] — обратно в [B, T, H, D]
                        let s = xt.shape();
                        let (b, t, h) = (s[0], s[1], s[2]);
                        let mut back = vec![0.0f32; dx.len()];
                        for bi in 0..b {
                            for hi in 0..h {
                                for ti in 0..t {
                                    let from = ((bi * h + hi) * t + ti) * d;
                                    let to = ((bi * t + ti) * h + hi) * d;
                                    back[to..to + d].copy_from_slice(&dx[from..from + d]);
                                }
                            }
                        }
                        xt.accum_grad(&back);
                    } else {
                        xt.accum_grad(&dx);
                    }
                }
            }
            Op::SiluMul(at, bt) => {
                let (a, b) = (at.data(), bt.data());
                if at.requires_grad() {
                    let da: Vec<f32> = (0..a.len())
                        .map(|i| {
                            let s = sigmoid(a[i]);
                            g[i] * b[i] * s * (1.0 + a[i] * (1.0 - s))
                        })
                        .collect();
                    at.accum_grad(&da);
                }
                if bt.requires_grad() {
                    let db: Vec<f32> = (0..a.len()).map(|i| g[i] * a[i] * sigmoid(a[i])).collect();
                    bt.accum_grad(&db);
                }
            }
            Op::CausalSoftmax(a, scale) => {
                if a.requires_grad() {
                    // как у softmax, плюс множитель scale; закрытые маской позиции: y = 0 → 0
                    let d = *a.shape().last().unwrap();
                    let mut ga = vec![0.0f32; a.numel()];
                    let ys: &[f32] = &y;
                    let scale = *scale;
                    par_rows(&mut ga, d, d, |r, orow| {
                        let (grow, yrow) = (&g[r * d..(r + 1) * d], &ys[r * d..(r + 1) * d]);
                        let dot: f32 = grow.iter().zip(yrow).map(|(a, b)| a * b).sum();
                        for j in 0..d {
                            orow[j] = scale * yrow[j] * (grow[j] - dot);
                        }
                    });
                    a.accum_grad(&ga);
                }
            }
            Op::CrossEntropy(a, targets, lse) => {
                if a.requires_grad() {
                    let v = a.shape()[1];
                    let counted = targets.iter().filter(|&&t| t != IGNORE).count();
                    let x = a.0.data.borrow();
                    let mut ga = vec![0.0f32; a.numel()];
                    let scale = g[0] / counted.max(1) as f32;
                    let lse_ref = lse.data();
                    let lse: &[f32] = &lse_ref;
                    // d/dx = (softmax(x) - one_hot(t)) / N, softmax через сохранённый log-sum-exp
                    let xs: &[f32] = &x;
                    par_rows(&mut ga, v, v, |r, grow| {
                        if targets[r] == IGNORE {
                            return; // строка не учитывается: градиент 0
                        }
                        let row = &xs[r * v..(r + 1) * v];
                        for (o, &z) in grow.iter_mut().zip(row) {
                            *o = (z - lse[r]).exp() * scale;
                        }
                        grow[targets[r]] -= scale;
                    });
                    a.accum_grad(&ga);
                }
            }
            Op::SliceRows(a, start, len) => {
                if a.requires_grad() {
                    let row_size = a.numel() / a.shape()[0];
                    let s = *start * row_size;
                    let e = (*start + *len) * row_size;
                    if a.is_gpu() {
                        let mut full_g = vec![0.0f32; a.numel()];
                        full_g[s..e].copy_from_slice(g);
                        a.accum_grad(&full_g);
                    } else {
                        let mut gr = a.0.grad.borrow_mut();
                        match gr.as_mut() {
                            None => {
                                let mut v = vec![0.0f32; a.numel()];
                                v[s..e].copy_from_slice(g);
                                *gr = Some(v);
                            }
                            Some(v) => {
                                for (dst, &src) in v[s..e].iter_mut().zip(g) {
                                    *dst += src;
                                }
                            }
                        }
                    }
                }
            }
            Op::PointerMix(zt, st, ct, eps) => {
                let v = *zt.shape().last().unwrap();
                let rows = st.numel();
                let (z, gs, c) = (zt.0.data.borrow(), st.0.data.borrow(), ct.0.data.borrow());
                let (z, gs, c): (&[f32], &[f32], &[f32]) = (&z, &gs, &c);
                // на строку: dz (V), dcopy (V), dgate (1) — один буфер, чтобы считать параллельно
                let w = 2 * v + 1;
                let mut buf = vec![0.0f32; rows * w];
                par_rows(&mut buf, w, 4 * v, |r, out| {
                    let (zr, cr, gr) = (&z[r * v..(r + 1) * v], &c[r * v..(r + 1) * v], &g[r * v..(r + 1) * v]);
                    let gate = sigmoid(gs[r]);
                    let max = zr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = zr.iter().map(|&x| (x - max).exp()).sum();
                    let (dz, rest) = out.split_at_mut(v);
                    let (dc, dg) = rest.split_at_mut(v);
                    // u = dy / p; dP = g·u, dcopy = (1 − g)·u, dgate = g(1 − g)·Σ u·(P − copy)
                    let (mut dot, mut dgate) = (0.0f32, 0.0f32);
                    for k in 0..v {
                        let p_voc = (zr[k] - max).exp() / sum;
                        let u = gr[k] / (gate * p_voc + (1.0 - gate) * cr[k] + eps);
                        dz[k] = p_voc; // пока храним P, ниже превратим в dz
                        dc[k] = (1.0 - gate) * u;
                        dot += gate * u * p_voc;
                        dgate += u * (p_voc - cr[k]);
                    }
                    // softmax: dz = P ⊙ (dP − Σ dP⊙P)
                    for k in 0..v {
                        let u = gr[k] / (gate * dz[k] + (1.0 - gate) * cr[k] + eps);
                        dz[k] *= gate * u - dot;
                    }
                    dg[0] = gate * (1.0 - gate) * dgate;
                });
                let pick = |from: usize, len: usize| -> Vec<f32> {
                    buf.chunks(w).flat_map(|row| row[from..from + len].iter().copied()).collect()
                };
                if zt.requires_grad() {
                    zt.accum_grad(&pick(0, v));
                }
                if ct.requires_grad() {
                    ct.accum_grad(&pick(v, v));
                }
                if st.requires_grad() {
                    st.accum_grad(&pick(2 * v, 1));
                }
            }
            Op::ScatterCols(a, ids) => {
                if a.requires_grad() {
                    let (b, t, s) = (a.shape()[0], a.shape()[1], a.shape()[2]);
                    // Пустой батч: делить на b·t нельзя, а собирать нечего.
                    let v = g.len().checked_div(b * t).unwrap_or(0);
                    let mut ga = vec![0.0f32; a.numel()];
                    for bi in 0..b {
                        let cols = &ids[bi * s..(bi + 1) * s];
                        for ti in 0..t {
                            let (row, grow) = ((bi * t + ti) * s, &g[(bi * t + ti) * v..(bi * t + ti + 1) * v]);
                            for (k, &id) in cols.iter().enumerate() {
                                ga[row + k] = grow[id];
                            }
                        }
                    }
                    a.accum_grad(&ga);
                }
            }
            Op::Embedding(w, ids) => {
                if w.requires_grad() {
                    let d = w.shape()[1];
                    let mut gw = vec![0.0f32; w.numel()];
                    for (r, &id) in ids.iter().enumerate() {
                        for j in 0..d {
                            gw[id * d + j] += g[r * d + j];
                        }
                    }
                    w.accum_grad(&gw);
                }
            }
            Op::RepeatKv(xt, groups) => {
                if xt.requires_grad() {
                    let s = xt.shape();
                    let (b, h_kv, t, d) = (s[0], s[1], s[2], s[3]);
                    let block = t * d;
                    let groups = *groups;
                    let mut dxt = vec![0.0f32; xt.numel()];
                    for bi in 0..b {
                        for hi in 0..h_kv {
                            let dst_offset = (bi * h_kv + hi) * block;
                            let dst_slice = &mut dxt[dst_offset..dst_offset + block];
                            for gi in 0..groups {
                                let src_offset = ((bi * h_kv + hi) * groups + gi) * block;
                                let src_slice = &g[src_offset..src_offset + block];
                                for i in 0..block {
                                    dst_slice[i] += src_slice[i];
                                }
                            }
                        }
                    }
                    xt.accum_grad(&dxt);
                }
            }
            Op::FlashAttnCausal(qt, kt, vt, scale) => {
                if qt.requires_grad() || kt.requires_grad() || vt.requires_grad() {
                    let qs = qt.shape();
                    let (b, h_q, t, d) = (qs[0], qs[1], qs[2], qs[3]);
                    let h_kv = kt.shape()[1];
                    let g_ratio = h_q / h_kv;
                    let scale = *scale;

                    let q_data = qt.data();
                    let k_data = kt.data();
                    let v_data = vt.data();
                    let o_data = &y;
                    let do_data = g;

                    let mut dq = vec![0.0f32; qt.numel()];
                    let mut dk = vec![0.0f32; kt.numel()];
                    let mut dv = vec![0.0f32; vt.numel()];

                    for bi in 0..b {
                        for hq in 0..h_q {
                            let hkv = hq / g_ratio;
                            for i in 0..t {
                                let qi_off = ((bi * h_q + hq) * t + i) * d;
                                let qi = &q_data[qi_off..qi_off + d];
                                let oi = &o_data[qi_off..qi_off + d];
                                let doi = &do_data[qi_off..qi_off + d];
                                let kb_off = (bi * h_kv + hkv) * t * d;

                                let di: f32 = doi.iter().zip(oi).map(|(a, b)| a * b).sum();

                                let n = i + 1;
                                let mut sc = Vec::with_capacity(n);
                                let mut max_s = f32::NEG_INFINITY;
                                for j in 0..n {
                                    let kj = &k_data[kb_off + j * d..kb_off + (j + 1) * d];
                                    let s = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                                    if s > max_s { max_s = s; }
                                    sc.push(s);
                                }
                                let mut sum_exp = 0.0f32;
                                for s in &mut sc {
                                    *s = (*s - max_s).exp();
                                    sum_exp += *s;
                                }
                                let inv_sum = 1.0 / sum_exp.max(1e-9);

                                for j in 0..n {
                                    let p_ij = sc[j] * inv_sum;
                                    let kj = &k_data[kb_off + j * d..kb_off + (j + 1) * d];
                                    let vj = &v_data[kb_off + j * d..kb_off + (j + 1) * d];

                                    let dp_ij: f32 = doi.iter().zip(vj).map(|(a, b)| a * b).sum();
                                    let ds_ij = p_ij * (dp_ij - di) * scale;

                                    let dqi = &mut dq[qi_off..qi_off + d];
                                    for c in 0..d {
                                        dqi[c] += ds_ij * kj[c];
                                    }

                                    let dkj = &mut dk[kb_off + j * d..kb_off + (j + 1) * d];
                                    let dvj = &mut dv[kb_off + j * d..kb_off + (j + 1) * d];
                                    for c in 0..d {
                                        dkj[c] += ds_ij * qi[c];
                                        dvj[c] += p_ij * doi[c];
                                    }
                                }
                            }
                        }
                    }

                    if qt.requires_grad() { qt.accum_grad(&dq); }
                    if kt.requires_grad() { kt.accum_grad(&dk); }
                    if vt.requires_grad() { vt.accum_grad(&dv); }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// операторы +, -, *, /, унарный минус
// ---------------------------------------------------------------------------

macro_rules! impl_binop {
    ($trait:ident, $method:ident) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(self, rhs)
            }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(&self, &rhs)
            }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(&self, rhs)
            }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(self, &rhs)
            }
        }
    };
}

impl_binop!(Add, add);
impl_binop!(Sub, sub);
impl_binop!(Mul, mul);
impl_binop!(Div, div);

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}

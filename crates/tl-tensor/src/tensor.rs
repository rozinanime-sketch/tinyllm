//! Тензор с автоградом (обратное дифференцирование по графу вычислений).
//!
//! Каждый `Tensor` — это дешёвая ссылка (`Rc`) на узел графа. Узел хранит данные,
//! форму, накопленный градиент и операцию, которой он получен (с ссылками на входы).

use std::cell::{Ref, RefCell};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::rng::Rng;
use crate::shape::numel;

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static NO_GRAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Выполняет `f`, не строя граф вычислений: результаты операций не требуют градиента
/// и не держат ссылок на входы. Для генерации и оценки — быстрее и экономнее по памяти.
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_GRAD.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(NO_GRAD.with(|c| c.replace(true)));
    f()
}

/// Операция, породившая тензор. Хранит входы, нужные для обратного прохода.
pub(crate) enum Op {
    Leaf,
    Add(Tensor, Tensor),
    Sub(Tensor, Tensor),
    Mul(Tensor, Tensor),
    Div(Tensor, Tensor),
    Neg(Tensor),
    MulScalar(Tensor, f32),
    AddScalar(Tensor),
    Pow(Tensor, f32),
    Exp(Tensor),
    Log(Tensor),
    Tanh(Tensor),
    Relu(Tensor),
    Gelu(Tensor),
    Silu(Tensor),
    MatMul(Tensor, Tensor),
    /// Транспонирование двух последних измерений.
    Transpose(Tensor),
    Reshape(Tensor),
    /// Перестановка осей: выход[.., i, ..] берёт ось perm[i] входа.
    Permute(Tensor, Vec<usize>),
    /// Сумма всех элементов -> скаляр.
    Sum(Tensor),
    /// Сумма по последнему измерению с сохранением оси: [.., d] -> [.., 1].
    SumLast(Tensor),
    /// Softmax по последнему измерению.
    Softmax(Tensor),
    /// Средняя кросс-энтропия: logits [N, V], targets длины N -> скаляр.
    /// Хранит log-sum-exp каждой строки из прямого прохода, чтобы не пересчитывать.
    CrossEntropy(Tensor, Vec<usize>, Vec<f32>),
    /// Выборка строк: weight [V, D], ids длины N -> [N, D].
    Embedding(Tensor, Vec<usize>),
    /// Раскладка по столбцам: a [B, T, S], ids [B, S] -> [B, T, V], out[b, t, ids[b, s]] += a[b, t, s].
    ScatterCols(Tensor, Vec<usize>),
    /// log(σ(gate) · softmax(logits) + (1 − σ(gate)) · copy + eps) построчно (копирующая голова).
    PointerMix(Tensor, Tensor, Tensor, f32),
}

impl Op {
    /// Имя операции для профилировщика.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Op::Leaf => "leaf",
            Op::Add(..) => "add",
            Op::Sub(..) => "sub",
            Op::Mul(..) => "mul",
            Op::Div(..) => "div",
            Op::Neg(_) => "neg",
            Op::MulScalar(..) => "mul_scalar",
            Op::AddScalar(_) => "add_scalar",
            Op::Pow(..) => "pow",
            Op::Exp(_) => "exp",
            Op::Log(_) => "log",
            Op::Tanh(_) => "tanh",
            Op::Relu(_) => "relu",
            Op::Gelu(_) => "gelu",
            Op::Silu(_) => "silu",
            Op::MatMul(..) => "matmul",
            Op::Transpose(_) => "transpose",
            Op::Reshape(_) => "reshape",
            Op::Permute(..) => "permute",
            Op::Sum(_) => "sum",
            Op::SumLast(_) => "sum_last",
            Op::Softmax(_) => "softmax",
            Op::CrossEntropy(..) => "cross_entropy",
            Op::Embedding(..) => "embedding",
            Op::ScatterCols(..) => "scatter_cols",
            Op::PointerMix(..) => "pointer_mix",
        }
    }

    pub(crate) fn parents(&self) -> Vec<&Tensor> {
        match self {
            Op::Leaf => vec![],
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) | Op::MatMul(a, b) => {
                vec![a, b]
            }
            Op::PointerMix(z, s, c, _) => vec![z, s, c],
            Op::Neg(a)
            | Op::MulScalar(a, _)
            | Op::AddScalar(a)
            | Op::Pow(a, _)
            | Op::Exp(a)
            | Op::Log(a)
            | Op::Tanh(a)
            | Op::Relu(a)
            | Op::Gelu(a)
            | Op::Silu(a)
            | Op::Transpose(a)
            | Op::Permute(a, _)
            | Op::Reshape(a)
            | Op::Sum(a)
            | Op::SumLast(a)
            | Op::Softmax(a)
            | Op::CrossEntropy(a, _, _)
            | Op::Embedding(a, _)
            | Op::ScatterCols(a, _) => vec![a],
        }
    }
}

pub(crate) struct Inner {
    pub(crate) id: usize,
    pub(crate) data: RefCell<Vec<f32>>,
    pub(crate) shape: Vec<usize>,
    pub(crate) grad: RefCell<Option<Vec<f32>>>,
    pub(crate) requires_grad: bool,
    pub(crate) op: Op,
}

#[derive(Clone)]
pub struct Tensor(pub(crate) Rc<Inner>);

impl Tensor {
    // ---------- конструкторы ----------

    pub(crate) fn build(data: Vec<f32>, shape: Vec<usize>, op: Op, requires_grad: bool) -> Tensor {
        assert_eq!(
            data.len(),
            numel(&shape),
            "data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        Tensor(Rc::new(Inner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            data: RefCell::new(data),
            shape,
            grad: RefCell::new(None),
            requires_grad,
            op,
        }))
    }

    /// Результат операции требует градиент, только если его требует хотя бы один вход.
    /// Иначе ссылки на входы отбрасываются, и граф не растёт зря.
    pub(crate) fn from_op(data: Vec<f32>, shape: Vec<usize>, op: Op) -> Tensor {
        let rg = !NO_GRAD.with(|c| c.get()) && op.parents().iter().any(|p| p.requires_grad());
        let op = if rg { op } else { Op::Leaf };
        Tensor::build(data, shape, op, rg)
    }

    /// Обычный тензор (без градиента).
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::build(data, shape.to_vec(), Op::Leaf, false)
    }

    /// Обучаемый параметр (лист графа с градиентом).
    pub fn param(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::build(data, shape.to_vec(), Op::Leaf, true)
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor::from_vec(vec![0.0; numel(shape)], shape)
    }

    pub fn ones(shape: &[usize]) -> Tensor {
        Tensor::from_vec(vec![1.0; numel(shape)], shape)
    }

    pub fn full(shape: &[usize], value: f32) -> Tensor {
        Tensor::from_vec(vec![value; numel(shape)], shape)
    }

    pub fn scalar(value: f32) -> Tensor {
        Tensor::from_vec(vec![value], &[1])
    }

    /// Нормальное распределение N(0, std²).
    pub fn randn(shape: &[usize], std: f32, rng: &mut Rng) -> Tensor {
        let data = (0..numel(shape)).map(|_| rng.normal() * std).collect();
        Tensor::from_vec(data, shape)
    }

    /// Равномерное распределение на [lo, hi).
    pub fn uniform(shape: &[usize], lo: f32, hi: f32, rng: &mut Rng) -> Tensor {
        let data = (0..numel(shape)).map(|_| lo + (hi - lo) * rng.next_f32()).collect();
        Tensor::from_vec(data, shape)
    }

    /// Копия тензора как обучаемого параметра.
    pub fn into_param(self) -> Tensor {
        Tensor::build(self.to_vec(), self.0.shape.clone(), Op::Leaf, true)
    }

    /// Копия данных без связи с графом.
    pub fn detach(&self) -> Tensor {
        Tensor::from_vec(self.to_vec(), &self.0.shape)
    }

    // ---------- доступ к данным ----------

    pub fn id(&self) -> usize {
        self.0.id
    }

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }

    pub fn numel(&self) -> usize {
        numel(&self.0.shape)
    }

    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    pub fn data(&self) -> Ref<'_, Vec<f32>> {
        self.0.data.borrow()
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.0.data.borrow().clone()
    }

    /// Значение одноэлементного тензора.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() needs a single-element tensor");
        self.0.data.borrow()[0]
    }

    pub fn set_data(&self, data: Vec<f32>) {
        assert_eq!(data.len(), self.numel());
        *self.0.data.borrow_mut() = data;
    }

    pub fn grad(&self) -> Option<Vec<f32>> {
        self.0.grad.borrow().clone()
    }

    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }

    /// Умножает накопленный градиент на `s`. Нужен для отсечения градиентов по норме.
    pub fn scale_grad(&self, s: f32) {
        if let Some(g) = self.0.grad.borrow_mut().as_mut() {
            for x in g.iter_mut() {
                *x *= s;
            }
        }
    }

    /// Применяет `f(данные, градиент)` к параметру. Нужен оптимизаторам.
    /// Если градиента нет, ничего не делает.
    pub fn update(&self, f: impl FnOnce(&mut [f32], &[f32])) {
        let g = self.0.grad.borrow();
        if let Some(g) = g.as_ref() {
            let mut d = self.0.data.borrow_mut();
            f(&mut d, g);
        }
    }

    // ---------- автоград ----------

    pub(crate) fn accum_grad(&self, add: &[f32]) {
        if !self.0.requires_grad {
            return;
        }
        let mut gr = self.0.grad.borrow_mut();
        match gr.as_mut() {
            None => *gr = Some(add.to_vec()),
            Some(v) => {
                for (x, a) in v.iter_mut().zip(add) {
                    *x += *a;
                }
            }
        }
    }

    /// Обратный проход от скалярного тензора (обычно — лосса).
    pub fn backward(&self) {
        assert_eq!(self.numel(), 1, "backward() needs a scalar tensor");
        assert!(self.0.requires_grad, "backward() on a tensor that does not require grad");

        // топологическая сортировка обходом в глубину (итеративно, без рекурсии)
        let mut order: Vec<Tensor> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::new();
        let mut stack: Vec<(Tensor, bool)> = vec![(self.clone(), false)];
        while let Some((t, expanded)) = stack.pop() {
            if expanded {
                order.push(t);
                continue;
            }
            if !visited.insert(t.id()) {
                continue;
            }
            stack.push((t.clone(), true));
            for p in t.0.op.parents() {
                if p.requires_grad() && !visited.contains(&p.id()) {
                    stack.push((p.clone(), false));
                }
            }
        }

        *self.0.grad.borrow_mut() = Some(vec![1.0]);
        let profile = crate::profile::enabled();
        for t in order.iter().rev() {
            if profile {
                let t0 = std::time::Instant::now();
                t.backward_step();
                crate::profile::record(t.0.op.name(), t0.elapsed());
            } else {
                t.backward_step();
            }
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.0.data.borrow();
        let preview: Vec<f32> = d.iter().take(8).copied().collect();
        write!(
            f,
            "Tensor(shape={:?}, requires_grad={}, data={:?}{})",
            self.0.shape,
            self.0.requires_grad,
            preview,
            if d.len() > 8 { ", ..." } else { "" }
        )
    }
}

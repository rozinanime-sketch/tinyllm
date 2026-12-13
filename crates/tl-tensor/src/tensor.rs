//! Тензор с автоградом (обратное дифференцирование по графу вычислений).
//!
//! Каждый `Tensor` — это дешёвая ссылка (`Rc`) на узел графа. Узел хранит данные,
//! форму, накопленный градиент и операцию, которой он получен (с ссылками на входы).
//!
//! Тензор может жить в видеопамяти (см. [`Tensor::to_gpu`] и модуль `gpu`): тогда данные
//! и градиент лежат в буферах видеокарты, а `data()`/`grad()` копируют их по требованию.

use std::cell::{Cell, Ref, RefCell};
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
/// Идёт ли сейчас вычисление внутри [`no_grad`].
/// Память графа вычислений под `root` на видеокарте по типам операций, породивших тензоры:
/// (операция, байт, тензоров), больше — первыми. Буфер, общий у нескольких тензоров
/// (reshape), считается один раз. Для поиска, что держит видеопамять до обратного прохода.
pub fn graph_memory(root: &Tensor) -> Vec<(&'static str, u64, usize)> {
    let mut seen_t = std::collections::HashSet::new();
    let mut seen_b = std::collections::HashSet::new();
    let mut by: std::collections::HashMap<&'static str, (u64, usize)> = std::collections::HashMap::new();
    let mut stack = vec![root.clone()];
    while let Some(t) = stack.pop() {
        if !seen_t.insert(t.0.id) {
            continue;
        }
        if let Some(b) = t.0.gpu.borrow().as_ref() {
            if seen_b.insert(std::rc::Rc::as_ptr(b) as usize) {
                let e = by.entry(t.0.op.name()).or_default();
                e.0 += (b.len() * 4) as u64;
                e.1 += 1;
            }
        }
        stack.extend(t.0.op.parents().into_iter().cloned());
    }
    let mut v: Vec<_> = by.into_iter().map(|(k, (b, n))| (k, b, n)).collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1));
    v
}

pub(crate) fn grad_disabled() -> bool {
    NO_GRAD.with(|c| c.get())
}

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
    /// softmax(scale · x) с причинной маской по двум последним осям [.., T, T].
    CausalSoftmax(Tensor, f32),
    /// Средняя кросс-энтропия: logits [N, V], targets длины N -> скаляр.
    /// Хранит log-sum-exp каждой строки из прямого прохода (тензор [N]), чтобы не пересчитывать.
    CrossEntropy(Tensor, Vec<usize>, Tensor),
    /// Выборка строк: weight [V, D], ids длины N -> [N, D].
    Embedding(Tensor, Vec<usize>),
    /// Раскладка по столбцам: a [B, T, S], ids [B, S] -> [B, T, V], out[b, t, ids[b, s]] += a[b, t, s].
    ScatterCols(Tensor, Vec<usize>),
    /// log(σ(gate) · softmax(logits) + (1 − σ(gate)) · copy + eps) построчно (копирующая голова).
    PointerMix(Tensor, Tensor, Tensor, f32),
    /// RMSNorm: x [.., D], γ [D]; хранит inv = 1/√(mean(x²) + eps) каждой строки (тензор [rows]).
    RmsNorm(Tensor, Tensor, Tensor),
    /// RoPE: x [.., D], таблицы cos и sin (без градиента), см. [`Tensor::rope`];
    /// флаг — вход [B, T, H, D] с перестановкой в [B, H, T, D] ([`Tensor::rope_heads`]).
    Rope(Tensor, Tensor, Tensor, bool),
    /// silu(a) · b (SwiGLU) одной операцией.
    SiluMul(Tensor, Tensor),
    /// Повторение KV-голов: x [B, H_kv, T, D] -> [B, H_kv * groups, T, D] (Grouped-Query Attention).
    RepeatKv(Tensor, usize),
    /// FlashAttention причинное внимание: Q [B, H_q, T, D], K [B, H_kv, T, D], V [B, H_kv, T, D], scale.
    FlashAttnCausal(Tensor, Tensor, Tensor, f32),
    /// Срез строк: x [N, ...], start, len -> [len, ...].
    SliceRows(Tensor, usize, usize),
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
            Op::CausalSoftmax(..) => "causal_softmax",
            Op::CrossEntropy(..) => "cross_entropy",
            Op::Embedding(..) => "embedding",
            Op::ScatterCols(..) => "scatter_cols",
            Op::PointerMix(..) => "pointer_mix",
            Op::RmsNorm(..) => "rms_norm",
            Op::Rope(..) => "rope",
            Op::SiluMul(..) => "silu_mul",
            Op::RepeatKv(..) => "repeat_kv",
            Op::FlashAttnCausal(..) => "flash_attn_causal",
            Op::SliceRows(..) => "slice_rows",
        }
    }

    pub(crate) fn parents(&self) -> Vec<&Tensor> {
        match self {
            Op::Leaf => vec![],
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) | Op::MatMul(a, b) => {
                vec![a, b]
            }
            Op::FlashAttnCausal(q, k, v, _) => vec![q, k, v],
            Op::PointerMix(z, s, c, _) => vec![z, s, c],
            Op::RmsNorm(x, gamma, _) => vec![x, gamma],
            Op::Rope(x, _, _, _) => vec![x],
            Op::SiluMul(a, b) => vec![a, b],
            Op::RepeatKv(a, _) => vec![a],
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
            | Op::CausalSoftmax(a, _)
            | Op::CrossEntropy(a, _, _)
            | Op::Embedding(a, _)
            | Op::SliceRows(a, _, _)
            | Op::ScatterCols(a, _) => vec![a],
        }
    }
}

pub(crate) struct Inner {
    pub(crate) id: usize,
    /// Данные в памяти процессора. У тензора на видеокарте — копия, верная при `host_ok`.
    pub(crate) data: RefCell<Vec<f32>>,
    pub(crate) shape: Vec<usize>,
    pub(crate) grad: RefCell<Option<Vec<f32>>>,
    pub(crate) requires_grad: bool,
    pub(crate) op: Op,
    /// Тензор живёт на видеокарте: операции с ним выполняются там.
    pub(crate) on_gpu: Cell<bool>,
    /// Данные в видеопамяти. У тензора процессора — загруженная копия (константы вроде маски).
    pub(crate) gpu: RefCell<Option<Rc<tl_gpu::Buffer>>>,
    pub(crate) grad_gpu: RefCell<Option<Rc<tl_gpu::Buffer>>>,
    pub(crate) host_ok: Cell<bool>,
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
            on_gpu: Cell::new(false),
            gpu: RefCell::new(None),
            grad_gpu: RefCell::new(None),
            host_ok: Cell::new(true),
        }))
    }

    /// Результат операции на видеокарте: данные только в буфере `buf`.
    pub(crate) fn from_gpu_op(buf: Rc<tl_gpu::Buffer>, shape: Vec<usize>, op: Op) -> Tensor {
        assert_eq!(buf.len(), numel(&shape), "buffer of {} floats for shape {:?}", buf.len(), shape);
        let rg = !NO_GRAD.with(|c| c.get()) && op.parents().iter().any(|p| p.requires_grad());
        let op = if rg { op } else { Op::Leaf };
        Tensor(Rc::new(Inner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            data: RefCell::new(Vec::new()),
            shape,
            grad: RefCell::new(None),
            requires_grad: rg,
            op,
            on_gpu: Cell::new(true),
            gpu: RefCell::new(Some(buf)),
            grad_gpu: RefCell::new(None),
            host_ok: Cell::new(false),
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

    /// Тензор живёт на видеокарте.
    pub fn is_gpu(&self) -> bool {
        self.0.on_gpu.get()
    }

    /// Переносит тензор на видеокарту (на месте: ссылки на него остаются верными).
    /// Все операции с ним дальше идут там же. Обычно так переносят параметры модели.
    pub fn to_gpu(&self) {
        if self.is_gpu() {
            return;
        }
        let buf = crate::gpu::upload(&self.0.data.borrow());
        *self.0.gpu.borrow_mut() = Some(buf);
        if let Some(g) = self.0.grad.borrow_mut().take() {
            *self.0.grad_gpu.borrow_mut() = Some(crate::gpu::upload(&g));
        }
        self.0.on_gpu.set(true);
    }

    /// Переносит тензор обратно в память процессора и освобождает буфер видеокарты.
    pub fn move_to_cpu(&self) {
        if !self.is_gpu() {
            return;
        }
        let _ = self.data();
        *self.0.gpu.borrow_mut() = None;
        if let Some(g_gpu) = self.0.grad_gpu.borrow_mut().take() {
            *self.0.grad.borrow_mut() = Some(crate::gpu::download(&g_gpu));
        }
        self.0.on_gpu.set(false);
    }

    /// Возвращает независимый тензор в памяти хоста (CPU).
    /// Если тензор уже на CPU, возвращает его клон.
    pub fn to_cpu(&self) -> Tensor {
        // Всегда настоящая копия. `clone()` вернул бы тот же узел (`Rc`): запись через
        // «независимую» копию меняла бы исходный тензор вместе с его градиентом, а для
        // тензора на видеокарте копия и так создавалась.
        Tensor::from_vec(self.to_vec(), self.shape())
    }

    /// Данные тензора. У тензора на видеокарте сначала копируются в память процессора.
    pub fn data(&self) -> Ref<'_, Vec<f32>> {
        if !self.0.host_ok.get() {
            let buf = self.0.gpu.borrow().clone().expect("data of a GPU tensor was released: its only user did not need it");
            *self.0.data.borrow_mut() = crate::gpu::download(&buf);
            self.0.host_ok.set(true);
        }
        self.0.data.borrow()
    }

    pub fn to_vec(&self) -> Vec<f32> {
        self.data().clone()
    }

    /// Значение одноэлементного тензора.
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() needs a single-element tensor");
        self.data()[0]
    }

    pub fn set_data(&self, data: Vec<f32>) {
        assert_eq!(data.len(), self.numel());
        // у тензора на видеокарте — новый буфер; у тензора процессора загруженная копия устарела
        *self.0.gpu.borrow_mut() = if self.is_gpu() { Some(crate::gpu::upload(&data)) } else { None };
        *self.0.data.borrow_mut() = data;
        self.0.host_ok.set(true);
    }

    pub fn grad(&self) -> Option<Vec<f32>> {
        if let Some(g) = self.0.grad_gpu.borrow().as_ref() {
            return Some(crate::gpu::download(g));
        }
        self.0.grad.borrow().clone()
    }

    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
        *self.0.grad_gpu.borrow_mut() = None;
    }

    /// Умножает накопленный градиент на `s`. Нужен для отсечения градиентов по норме.
    pub fn scale_grad(&self, s: f32) {
        if let Some(g) = self.0.grad_gpu.borrow().as_ref() {
            crate::gpu::scale_in_place(g, s);
        }
        if let Some(g) = self.0.grad.borrow_mut().as_mut() {
            for x in g.iter_mut() {
                *x *= s;
            }
        }
    }

    /// Σ градиент² (0, если градиента нет) — для нормы градиента.
    pub fn grad_sq_sum(&self) -> f64 {
        if let Some(g) = self.0.grad_gpu.borrow().as_ref() {
            return crate::gpu::sum_squares(g) as f64;
        }
        self.0.grad.borrow().as_ref().map_or(0.0, |g| g.iter().map(|&x| (x as f64) * (x as f64)).sum())
    }

    /// Σ градиент² по всем тензорам: градиенты на видеокарте считаются там и скачивается
    /// одно число (одна синхронизация на все параметры, а не по одной на каждый).
    pub fn grad_sq_sum_all(params: &[Tensor]) -> f64 {
        let on_gpu: Vec<Rc<tl_gpu::Buffer>> = params.iter().filter_map(|p| p.0.grad_gpu.borrow().clone()).collect();
        let cpu: f64 = params.iter().filter(|p| p.0.grad_gpu.borrow().is_none()).map(Tensor::grad_sq_sum).sum();
        cpu + crate::gpu::sum_squares_all(&on_gpu) as f64
    }

    /// Применяет `f(данные, градиент)` к параметру. Нужен оптимизаторам.
    /// Если градиента нет, ничего не делает. У тензора на видеокарте данные копируются
    /// туда и обратно — для обучения там есть [`Tensor::adamw_step`].
    pub fn update(&self, f: impl FnOnce(&mut [f32], &[f32])) {
        let Some(g) = self.grad() else { return };
        self.data(); // копия с видеокарты, если нужна
        let mut d = self.0.data.borrow_mut();
        f(&mut d, &g);
        *self.0.gpu.borrow_mut() = if self.is_gpu() { Some(crate::gpu::upload(&d)) } else { None };
    }

    /// Шаг AdamW для параметра с состоянием `m`, `v` (той же формы; на видеокарте — там же,
    /// где параметр). `t` — номер шага с 1. Без градиента ничего не делает.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(&self, m: &Tensor, v: &Tensor, lr: f32, beta1: f32, beta2: f32, eps: f32, decay: f32, t: i32) {
        if self.is_gpu() {
            m.to_gpu();
            v.to_gpu();
            crate::gpu::adamw(self, m, v, tl_gpu::AdamW { lr, beta1, beta2, eps, weight_decay: decay, t });
            return;
        }
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        let (mut md, mut vd) = (m.0.data.borrow_mut(), v.0.data.borrow_mut());
        self.update(|w, g| {
            for i in 0..w.len() {
                md[i] = beta1 * md[i] + (1.0 - beta1) * g[i];
                vd[i] = beta2 * vd[i] + (1.0 - beta2) * g[i] * g[i];
                let m_hat = md[i] / bc1;
                let v_hat = vd[i] / bc2;
                w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + decay * w[i]);
            }
        });
    }

    // ---------- автоград ----------

    pub(crate) fn accum_grad(&self, add: &[f32]) {
        if !self.0.requires_grad {
            return;
        }
        if self.is_gpu() {
            crate::gpu::accum_grad(self, &crate::gpu::upload(add));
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

    /// Обратный проход от скалярного тензора (обычно — лосса). Градиенты остаются только
    /// у листьев графа (параметров), как в PyTorch.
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

        if self.is_gpu() {
            *self.0.grad_gpu.borrow_mut() = Some(crate::gpu::upload(&[1.0]));
        } else {
            *self.0.grad.borrow_mut() = Some(vec![1.0]);
        }
        let profile = crate::profile::enabled();
        // узлы от корня к листьям: потребители тензора всегда раньше него самого
        while let Some(t) = order.pop() {
            if profile {
                let t0 = std::time::Instant::now();
                t.backward_step();
                crate::profile::record(t.0.op.name(), t0.elapsed());
            } else {
                t.backward_step();
            }
            if !matches!(t.0.op, Op::Leaf) {
                // градиент промежуточного узла уже передан входам и больше не нужен:
                // без этого градиенты всех активаций жили бы до конца шага (вдвое больше памяти)
                t.zero_grad();
                // и его значения тоже: их читали только обратные шаги потребителей и его
                // собственный, все уже сделаны. Иначе список узлов держал бы в видеопамяти
                // все активации до конца прохода (у medium пик шага 3.5 ГБ). Корень (loss)
                // оставляем: его читают после backward
                if t.is_gpu() && t.0.id != self.0.id {
                    *t.0.gpu.borrow_mut() = None;
                }
            }
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.data();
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

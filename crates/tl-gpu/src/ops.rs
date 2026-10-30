//! Операции autograd на видеокарте: прямые и обратные проходы, повторяющие tl-tensor
//! (поэлементные с broadcasting, softmax, кросс-энтропия, эмбеддинги, перестановка осей).
//!
//! Формы передаются явно: буфер — просто массив чисел. Поддерживается до 4 измерений
//! (больше модели не нужно). Обратные проходы принимают `acc`: прибавить к `dx`
//! (как `accum_grad` в tl-tensor) или перезаписать.

use crate::{Batch, Buffer};

/// Цель, которая не учитывается в кросс-энтропии (как `tl_tensor::IGNORE`, но u32).
pub const IGNORE: u32 = u32::MAX;
/// Больше групп за один запуск Vulkan не гарантирует; ядра обходят остальное циклом.
const MAX_GROUPS: usize = 65535;

#[derive(Clone, Copy, Debug)]
pub enum Unary {
    Neg,
    MulScalar(f32),
    AddScalar(f32),
    Pow(f32),
    Exp,
    Log,
    Tanh,
    Relu,
    Gelu,
    Silu,
}

impl Unary {
    /// Код операции и параметр — как в shaders/unary.comp.
    fn code(self) -> (u32, f32) {
        match self {
            Unary::Neg => (0, 0.0),
            Unary::MulScalar(s) => (1, s),
            Unary::AddScalar(s) => (2, s),
            Unary::Pow(p) => (3, p),
            Unary::Exp => (4, 0.0),
            Unary::Log => (5, 0.0),
            Unary::Tanh => (6, 0.0),
            Unary::Relu => (7, 0.0),
            Unary::Gelu => (8, 0.0),
            Unary::Silu => (9, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

/// По какому входу бинарной операции считается градиент.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Форма из ≤4 измерений, дополненная единицами спереди.
fn pad4(shape: &[usize]) -> [u32; 4] {
    assert!(shape.len() <= 4, "tl-gpu supports up to 4 dimensions, got {shape:?}");
    let mut out = [1u32; 4];
    for (o, &d) in out[4 - shape.len()..].iter_mut().zip(shape) {
        *o = d as u32;
    }
    out
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| {
            let da = if i + a.len() < n { 1 } else { a[i + a.len() - n] };
            let db = if i + b.len() < n { 1 } else { b[i + b.len() - n] };
            assert!(da == db || da == 1 || db == 1, "shapes {a:?} and {b:?} are not broadcastable");
            da.max(db)
        })
        .collect()
}

/// Шаги `src` по осям результата формы `out` (4 измерения); 0 там, где `src` растянут.
fn bstrides(src: &[usize], out: &[usize]) -> [u32; 4] {
    let (s, o) = (pad4(src), pad4(out));
    let mut st = [0u32; 4];
    let mut acc = 1u32;
    for i in (0..4).rev() {
        st[i] = if s[i] == 1 && o[i] != 1 { 0 } else { acc };
        acc *= s[i];
    }
    st
}

/// С какой длины суммы градиент растянутого входа считается группой на элемент
/// (`binary_grad_red`), а не потоком на элемент (`binary_grad`).
const REDUCE_ROWS_FROM: usize = 64;

/// Группы для ядер «строка на подгруппу» (8 подгрупп по 32 потока в группе из 256).
fn subgroup_row_groups(rows: usize) -> [u32; 3] {
    [rows.div_ceil(8).clamp(1, MAX_GROUPS) as u32, 1, 1]
}

pub(crate) fn flat_groups(n: usize) -> [u32; 3] {
    [n.div_ceil(256).clamp(1, MAX_GROUPS) as u32, 1, 1]
}

fn row_groups(rows: usize) -> [u32; 3] {
    [rows.clamp(1, MAX_GROUPS) as u32, 1, 1]
}

fn check(b: &Buffer, len: usize, what: &str) {
    assert!(b.len() >= len, "{what}: buffer of {} floats, need {len}", b.len());
}

/// Индекс для обратного прохода эмбеддинга: для каждого токена — список строк, где он стоит
/// (`rows[starts[v]..starts[v + 1]]`). Строится процессором: токены и так лежат у него.
pub fn embedding_index(ids: &[usize], vocab: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0u32; vocab + 1];
    for &id in ids {
        assert!(id < vocab, "token id {id} out of range for vocab {vocab}");
        starts[id + 1] += 1;
    }
    for v in 0..vocab {
        starts[v + 1] += starts[v];
    }
    let mut next = starts.clone();
    let mut rows = vec![0u32; ids.len()];
    for (r, &id) in ids.iter().enumerate() {
        rows[next[id] as usize] = r as u32;
        next[id] += 1;
    }
    (starts, rows)
}

impl Batch<'_> {
    /// Все элементы буфера = value.
    pub fn fill(&mut self, x: &Buffer, value: f32) {
        let n = x.len();
        self.run(&self.gpu.kernels.fill, &[x], &[n as u32, value.to_bits()], flat_groups(n));
    }

    /// y = op(x), n = x.len(). `y` может быть тем же буфером, что `x`.
    pub fn unary(&mut self, op: Unary, x: &Buffer, y: &Buffer) {
        let n = x.len();
        check(y, n, "unary");
        let (code, s) = op.code();
        self.run(&self.gpu.kernels.unary, &[x, y], &[n as u32, code, s.to_bits()], flat_groups(n));
    }

    /// dx (+)= ∂op/∂x · g; `y` — выход прямого прохода (нужен exp и tanh).
    pub fn unary_grad(&mut self, op: Unary, g: &Buffer, x: &Buffer, y: &Buffer, dx: &Buffer, acc: bool) {
        let n = x.len();
        check(g, n, "unary_grad g");
        check(dx, n, "unary_grad dx");
        let (code, s) = op.code();
        let push = [n as u32, code, s.to_bits(), acc as u32];
        self.run(&self.gpu.kernels.unary_grad, &[g, x, y, dx], &push, flat_groups(n));
    }

    /// out = a ∘ b с broadcasting; возвращает форму результата.
    pub fn binary(&mut self, op: Binary, a: &Buffer, sa: &[usize], b: &Buffer, sb: &[usize], out: &Buffer) -> Vec<usize> {
        let shape = broadcast_shape(sa, sb);
        let n = numel(&shape);
        check(a, numel(sa), "binary a");
        check(b, numel(sb), "binary b");
        check(out, n, "binary out");
        let mut push = Vec::with_capacity(14);
        push.extend(pad4(&shape));
        push.extend(bstrides(sa, &shape));
        push.extend(bstrides(sb, &shape));
        push.extend([n as u32, op as u32]);
        self.run(&self.gpu.kernels.binary, &[a, b, out], &push, flat_groups(n));
        shape
    }

    /// Градиент входа `side` бинарной операции: dx (+)= свёртка f(g, a, b) по растянутым осям.
    #[allow(clippy::too_many_arguments)]
    pub fn binary_grad(
        &mut self,
        op: Binary,
        side: Side,
        g: &Buffer,
        a: &Buffer,
        sa: &[usize],
        b: &Buffer,
        sb: &[usize],
        dx: &Buffer,
        acc: bool,
    ) {
        let shape = broadcast_shape(sa, sb);
        // x — вход, по которому берём градиент, y — другой
        let (x, sx, y, sy) = if side == Side::A { (a, sa, b, sb) } else { (b, sb, a, sa) };
        let code = match (op, side) {
            (Binary::Add, _) | (Binary::Sub, Side::A) => 0,
            (Binary::Sub, Side::B) => 1,
            (Binary::Mul, _) => 2,
            (Binary::Div, Side::A) => 3,
            (Binary::Div, Side::B) => 4,
        };
        let n = numel(sx);
        // все трёх одной формы — простой путь ядра (код + 8)
        let code = if pad4(sx) == pad4(&shape) && pad4(sy) == pad4(&shape) { code + 8 } else { code };
        check(g, numel(&shape), "binary_grad g");
        check(dx, n, "binary_grad dx");
        let mut push = Vec::with_capacity(15);
        push.extend(pad4(&shape));
        push.extend(pad4(sx));
        push.extend(bstrides(sy, &shape));
        push.extend([n as u32, code, acc as u32]);
        // по скольким элементам результата суммируется каждый элемент x
        let count = numel(&shape) / n.max(1);
        if count >= REDUCE_ROWS_FROM {
            self.run(&self.gpu.kernels.binary_grad_red, &[g, x, y, dx], &push, row_groups(n));
        } else {
            self.run(&self.gpu.kernels.binary_grad, &[g, x, y, dx], &push, flat_groups(n));
        }
    }

    /// out (+)= src с переставленными осями: ось i результата — ось perm[i] источника.
    pub fn permute(&mut self, src: &Buffer, shape: &[usize], perm: &[usize], out: &Buffer, acc: bool) {
        assert_eq!(perm.len(), shape.len(), "permute: perm {perm:?} for shape {shape:?}");
        let n = numel(shape);
        check(src, n, "permute src");
        check(out, n, "permute out");
        let nd = shape.len();
        let mut strides = vec![1usize; nd];
        for i in (0..nd.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
        let mut st = [0u32; 4];
        for (i, &p) in perm.iter().enumerate() {
            st[4 - nd + i] = strides[p] as u32;
        }
        let mut push = Vec::with_capacity(10);
        push.extend(pad4(&out_shape));
        push.extend(st);
        push.extend([n as u32, acc as u32]);
        self.run(&self.gpu.kernels.permute, &[src, out], &push, flat_groups(n));
    }

    /// out[r] = Σ x[r, ..d]: sum_last при rows строк, сумма всего при rows = 1.
    pub fn sum_rows(&mut self, x: &Buffer, rows: usize, d: usize, out: &Buffer) {
        self.reduce_rows(x, rows, d, out, false, 0);
    }

    /// out[off + r] = Σ x[r, ..d]² — для нормы градиента: суммы всех параметров можно
    /// сложить в один буфер (по ячейке на параметр) и скачать одно итоговое число.
    pub fn sum_squares(&mut self, x: &Buffer, rows: usize, d: usize, out: &Buffer, off: usize) {
        self.reduce_rows(x, rows, d, out, true, off);
    }

    fn reduce_rows(&mut self, x: &Buffer, rows: usize, d: usize, out: &Buffer, sq: bool, off: usize) {
        check(x, rows * d, "sum_rows x");
        check(out, off + rows, "sum_rows out");
        let push = [rows as u32, d as u32, sq as u32, off as u32];
        self.run(&self.gpu.kernels.sum_rows, &[x, out], &push, row_groups(rows));
    }

    /// dx[i] (+)= g[i / d], i < n — обратный проход sum_rows.
    pub fn expand_rows(&mut self, g: &Buffer, n: usize, d: usize, dx: &Buffer, acc: bool) {
        check(g, n / d, "expand_rows g");
        check(dx, n, "expand_rows dx");
        self.run(&self.gpu.kernels.expand_rows, &[g, dx], &[n as u32, d as u32, acc as u32], flat_groups(n));
    }

    pub fn softmax(&mut self, x: &Buffer, rows: usize, d: usize, y: &Buffer) {
        check(x, rows * d, "softmax x");
        check(y, rows * d, "softmax y");
        self.run(&self.gpu.kernels.softmax, &[x, y], &[rows as u32, d as u32], row_groups(rows));
    }

    pub fn softmax_grad(&mut self, g: &Buffer, y: &Buffer, rows: usize, d: usize, dx: &Buffer, acc: bool) {
        check(g, rows * d, "softmax_grad g");
        check(dx, rows * d, "softmax_grad dx");
        let push = [rows as u32, d as u32, acc as u32];
        self.run(&self.gpu.kernels.softmax_grad, &[g, y, dx], &push, row_groups(rows));
    }

    /// y = softmax(scale · x) по строкам длины t, строка r видит столбцы 0..=r % t
    /// (причинная маска внимания [.., T, T]); закрытые позиции — 0.
    pub fn causal_softmax(&mut self, x: &Buffer, rows: usize, t: usize, scale: f32, y: &Buffer) {
        check(x, rows * t, "causal_softmax x");
        check(y, rows * t, "causal_softmax y");
        let push = [rows as u32, t as u32, scale.to_bits()];
        self.run(&self.gpu.kernels.causal_softmax, &[x, y], &push, subgroup_row_groups(rows));
    }

    /// dx (+)= scale · y ⊙ (g − Σ g⊙y).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_softmax_grad(&mut self, g: &Buffer, y: &Buffer, rows: usize, t: usize, scale: f32, dx: &Buffer, acc: bool) {
        check(g, rows * t, "causal_softmax_grad g");
        check(dx, rows * t, "causal_softmax_grad dx");
        let push = [rows as u32, t as u32, scale.to_bits(), acc as u32];
        self.run(&self.gpu.kernels.causal_softmax_grad, &[g, y, dx], &push, subgroup_row_groups(rows));
    }

    /// Кросс-энтропия по строкам логитов x [rows, v]: lse[r] и loss[r] (0 для IGNORE).
    /// Среднюю потерю даёт `sum_rows(loss, 1, rows)` и деление на число учтённых строк.
    pub fn cross_entropy(&mut self, x: &Buffer, targets: &Buffer, rows: usize, v: usize, lse: &Buffer, loss: &Buffer) {
        check(x, rows * v, "cross_entropy x");
        check(targets, rows, "cross_entropy targets");
        check(lse, rows, "cross_entropy lse");
        check(loss, rows, "cross_entropy loss");
        self.run(&self.gpu.kernels.cross_entropy, &[x, targets, lse, loss], &[rows as u32, v as u32], row_groups(rows));
    }

    /// dx (+)= (softmax(x) − onehot(t)) · gloss[0] / counted.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_grad(
        &mut self,
        x: &Buffer,
        targets: &Buffer,
        lse: &Buffer,
        gloss: &Buffer,
        rows: usize,
        v: usize,
        counted: usize,
        dx: &Buffer,
        acc: bool,
    ) {
        let n = rows * v;
        check(dx, n, "cross_entropy_grad dx");
        let push = [n as u32, v as u32, (1.0 / counted.max(1) as f32).to_bits(), acc as u32];
        self.run(&self.gpu.kernels.cross_entropy_grad, &[x, targets, lse, gloss, dx], &push, flat_groups(n));
    }

    /// out [ids.len(), d] = строки w [V, d]; `ids` — буфер из `upload_u32`.
    pub fn embedding(&mut self, w: &Buffer, ids: &Buffer, d: usize, out: &Buffer) {
        let n = ids.len() * d;
        check(out, n, "embedding out");
        self.run(&self.gpu.kernels.embedding, &[w, ids, out], &[n as u32, d as u32], flat_groups(n));
    }

    /// RMSNorm строк x [rows, d]: y = x · inv · γ; inv [rows] — для обратного прохода.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(&mut self, x: &Buffer, gamma: &Buffer, rows: usize, d: usize, eps: f32, y: &Buffer, inv: &Buffer) {
        check(x, rows * d, "rms_norm x");
        check(gamma, d, "rms_norm gamma");
        check(y, rows * d, "rms_norm y");
        check(inv, rows, "rms_norm inv");
        let push = [rows as u32, d as u32, eps.to_bits()];
        self.run(&self.gpu.kernels.rms_norm, &[x, gamma, y, inv], &push, row_groups(rows));
    }

    /// Градиенты RMSNorm: dx (если есть) и dγ (если есть), каждый со своим `acc`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_grad(
        &mut self,
        g: &Buffer,
        x: &Buffer,
        gamma: &Buffer,
        inv: &Buffer,
        rows: usize,
        d: usize,
        dx: Option<(&Buffer, bool)>,
        dgamma: Option<(&Buffer, bool)>,
    ) {
        check(g, rows * d, "rms_norm_grad g");
        if let Some((dx, acc)) = dx {
            check(dx, rows * d, "rms_norm_grad dx");
            let push = [rows as u32, d as u32, acc as u32];
            self.run(&self.gpu.kernels.rms_norm_grad, &[g, x, gamma, inv, dx], &push, row_groups(rows));
        }
        if let Some((dw, acc)) = dgamma {
            check(dw, d, "rms_norm_grad dgamma");
            const BLOCK: usize = 64;
            let blocks = rows.div_ceil(BLOCK);
            let part = self.temp(blocks * d);
            let push = [rows as u32, d as u32, BLOCK as u32];
            self.run(&self.gpu.kernels.rms_norm_grad_gamma, &[g, x, inv, &part], &push, flat_groups(blocks * d));
            let push = [blocks as u32, d as u32, acc as u32];
            self.run(&self.gpu.kernels.col_sum, &[&part, dw], &push, flat_groups(d));
            self.keep(part);
        }
    }

    /// RoPE: out (+)= x · cos + rotate_half(x) · sin по последней оси длины `d`; таблицы на `cn`
    /// чисел (элемент i берёт i % cn). `back` — градиент: x — это g, out — dx.
    /// `heads` = Some((H, T)) — заодно перестановка [B, T, H, D] -> [B, H, T, D] (при `back` —
    /// обратно); таблицы тогда [T, D].
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &mut self,
        x: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        n: usize,
        d: usize,
        cn: usize,
        heads: Option<(usize, usize)>,
        back: bool,
        out: &Buffer,
        acc: bool,
    ) {
        assert!(d.is_multiple_of(2) && n.is_multiple_of(d) && cn.is_multiple_of(d), "rope: bad sizes n={n} d={d} cn={cn}");
        let (h, t) = heads.unwrap_or((0, 0));
        assert!(heads.is_none() || (cn == t * d && n.is_multiple_of(h * t * d)), "rope: bad head sizes");
        check(x, n, "rope x");
        check(cos, cn, "rope cos");
        check(sin, cn, "rope sin");
        check(out, n, "rope out");
        let push = [n as u32, d as u32, cn as u32, back as u32, acc as u32, h as u32, t as u32];
        self.run(&self.gpu.kernels.rope, &[x, cos, sin, out], &push, flat_groups(n));
    }

    /// silu(a) · b: mode 0 — значение, 1 — градиент по a, 2 — по b (g нужен для 1 и 2).
    #[allow(clippy::too_many_arguments)]
    pub fn silu_mul(&mut self, a: &Buffer, b: &Buffer, g: &Buffer, n: usize, mode: u32, out: &Buffer, acc: bool) {
        check(a, n, "silu_mul a");
        check(b, n, "silu_mul b");
        check(out, n, "silu_mul out");
        let push = [n as u32, mode, acc as u32];
        self.run(&self.gpu.kernels.silu_mul, &[a, b, g, out], &push, flat_groups(n));
    }

    /// Оба градиента silu(a) · b одним проходом: (da, acc), (db, acc).
    #[allow(clippy::too_many_arguments)]
    pub fn silu_mul_grad(&mut self, a: &Buffer, b: &Buffer, g: &Buffer, n: usize, da: (&Buffer, bool), db: (&Buffer, bool)) {
        check(g, n, "silu_mul_grad g");
        check(da.0, n, "silu_mul_grad da");
        check(db.0, n, "silu_mul_grad db");
        let push = [n as u32, da.1 as u32, db.1 as u32];
        self.run(&self.gpu.kernels.silu_mul_grad, &[a, b, g, da.0, db.0], &push, flat_groups(n));
    }

    /// Наибольшая длина кэша для [`Batch::attn_decode`] (оценки лежат в общей памяти группы).
    pub const ATTN_DECODE_MAX_T: usize = 2048;

    /// Внимание нового токена по кэшу: o[b, h] = softmax(scale · q[b, h] · K[b, hkv, ..=pos[b]]ᵀ) · V[b, hkv, ..=pos[b]].
    /// q и o [B, H_q, D], K и V [B, H_kv, T, D], `pos` — B позиций из `upload_u32`.
    /// Поддерживает как MHA (H_q == H_kv), так и GQA (H_q кратно H_kv).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(&mut self, q: &Buffer, k: &Buffer, v: &Buffer, pos: &Buffer, b: usize, h_q: usize, h_kv: usize, t: usize, d: usize, scale: f32, o: &Buffer) {
        assert!(t <= Self::ATTN_DECODE_MAX_T, "attn_decode: cache of {t} positions, at most {}", Self::ATTN_DECODE_MAX_T);
        check(q, b * h_q * d, "attn_decode q");
        check(k, b * h_kv * t * d, "attn_decode k");
        check(v, b * h_kv * t * d, "attn_decode v");
        check(pos, b, "attn_decode pos");
        check(o, b * h_q * d, "attn_decode o");
        let push = [b as u32, h_q as u32, h_kv as u32, t as u32, d as u32, scale.to_bits()];
        self.run(&self.gpu.kernels.attn_decode, &[q, k, v, pos, o], &push, row_groups(b * h_q));
    }

    /// Повторение KV-голов: src [B, H_kv, T, D] -> out [B, H_kv * groups, T, D].
    pub fn repeat_kv(&mut self, src: &Buffer, n: usize, block: usize, groups: usize, out: &Buffer) {
        check(src, n / groups, "repeat_kv src");
        check(out, n, "repeat_kv out");
        let push = [n as u32, block as u32, groups as u32];
        self.run(&self.gpu.kernels.repeat_kv, &[src, out], &push, flat_groups(n));
    }

    /// Обратный проход повторения KV-голов: g [B, H_kv * groups, T, D] -> dx [B, H_kv, T, D].
    pub fn repeat_kv_grad(&mut self, g: &Buffer, n: usize, block: usize, groups: usize, dx: &Buffer, acc: bool) {
        check(g, n * groups, "repeat_kv_grad g");
        check(dx, n, "repeat_kv_grad dx");
        let push = [n as u32, block as u32, groups as u32, acc as u32];
        self.run(&self.gpu.kernels.repeat_kv_grad, &[g, dx], &push, flat_groups(n));
    }

    /// Causal FlashAttention: онлайн-софтмакс в shared memory без материализации матрицы T×T в глобальной памяти.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_causal(&mut self, q: &Buffer, k: &Buffer, v: &Buffer, b: usize, h_q: usize, h_kv: usize, t: usize, d: usize, scale: f32, o: &Buffer) {
        check(q, b * h_q * t * d, "flash_attn_causal q");
        check(k, b * h_kv * t * d, "flash_attn_causal k");
        check(v, b * h_kv * t * d, "flash_attn_causal v");
        check(o, b * h_q * t * d, "flash_attn_causal o");
        let push = [b as u32, h_q as u32, h_kv as u32, t as u32, d as u32, scale.to_bits()];
        self.run(&self.gpu.kernels.flash_attn_causal, &[q, k, v, o], &push, row_groups(b * h_q * t));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_causal_grad(
        &mut self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        o: &Buffer,
        do_: &Buffer,
        b: usize,
        h_q: usize,
        h_kv: usize,
        t: usize,
        d: usize,
        scale: f32,
        dq: &Buffer,
        dk: &Buffer,
        dv: &Buffer,
    ) {
        check(q, b * h_q * t * d, "flash_attn_causal_grad q");
        check(k, b * h_kv * t * d, "flash_attn_causal_grad k");
        check(v, b * h_kv * t * d, "flash_attn_causal_grad v");
        check(o, b * h_q * t * d, "flash_attn_causal_grad o");
        check(do_, b * h_q * t * d, "flash_attn_causal_grad do_");
        check(dq, b * h_q * t * d, "flash_attn_causal_grad dq");
        check(dk, b * h_kv * t * d, "flash_attn_causal_grad dk");
        check(dv, b * h_kv * t * d, "flash_attn_causal_grad dv");
        let push = [b as u32, h_q as u32, h_kv as u32, t as u32, d as u32, scale.to_bits()];
        self.run(
            &self.gpu.kernels.flash_attn_causal_grad,
            &[q, k, v, o, do_, dq, dk, dv],
            &push,
            row_groups(b * h_q * t),
        );
    }

    /// Запись на место: dst[rows[i], :, starts[i] + j, :] = src[i, :, j, :] для dst [N, H, dst_t, d]
    /// и src [n, H, t, d]. `at` — пары (rows[i], starts[i]) из `upload_u32`. Нужна KV-кэшу.
    #[allow(clippy::too_many_arguments)]
    pub fn write_rows(&mut self, dst: &Buffer, src: &Buffer, at: &Buffer, n: usize, h: usize, t: usize, d: usize, dst_t: usize) {
        let len = n * h * t * d;
        check(src, len, "write_rows src");
        check(at, 2 * n, "write_rows at");
        let push = [n as u32, h as u32, t as u32, d as u32, dst_t as u32];
        self.run(&self.gpu.kernels.write_rows, &[dst, src, at], &push, flat_groups(len));
    }

    /// dw [V, d] (+)= Σ g по строкам каждого токена; `starts`, `rows` — из [`embedding_index`].
    pub fn embedding_grad(&mut self, g: &Buffer, starts: &Buffer, rows: &Buffer, d: usize, dw: &Buffer, acc: bool) {
        let n = (starts.len() - 1) * d;
        check(dw, n, "embedding_grad dw");
        let push = [n as u32, d as u32, acc as u32];
        self.run(&self.gpu.kernels.embedding_grad, &[g, starts, rows, dw], &push, flat_groups(n));
    }
}

/// Параметры шага AdamW (как tl_nn::AdamWConfig) и номер шага `t` (с 1).
#[derive(Clone, Copy, Debug)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub t: i32,
}

/// Позиции каждой строки `ids` [B, S], сгруппированные по токену, — для `scatter_cols`.
pub struct ScatterIndex {
    /// Позиции s, сгруппированные по токену внутри своей строки.
    pub pos: Vec<u32>,
    /// Начала групп в `pos` (всего групп + 1), затем начала строк в списке групп (B + 1).
    pub starts: Vec<u32>,
    /// Токен каждой группы.
    pub uid: Vec<u32>,
    /// С какого места в `starts` идут начала строк.
    pub rows_at: u32,
}

pub fn scatter_index(ids: &[usize], b: usize, s: usize) -> ScatterIndex {
    assert_eq!(ids.len(), b * s, "scatter_index: {} ids for [{b}, {s}]", ids.len());
    let (mut pos, mut ustart, mut uid, mut bstart) = (Vec::new(), Vec::new(), Vec::new(), vec![0u32]);
    for bi in 0..b {
        let row = &ids[bi * s..(bi + 1) * s];
        let mut order: Vec<usize> = (0..s).collect();
        order.sort_by_key(|&p| (row[p], p));
        for (k, &p) in order.iter().enumerate() {
            if k == 0 || row[p] != row[order[k - 1]] {
                ustart.push(pos.len() as u32);
                uid.push(row[p] as u32);
            }
            pos.push(p as u32);
        }
        bstart.push(uid.len() as u32);
    }
    ustart.push(pos.len() as u32);
    let rows_at = ustart.len() as u32;
    ustart.extend(bstart);
    ScatterIndex { pos, starts: ustart, uid, rows_at }
}

impl Batch<'_> {
    /// Шаг AdamW для одного параметра: w, m, v меняются на месте. Затухание весов —
    /// только для матриц (`matrix`), как в tl-nn. `grad_scale` — множитель обрезки по норме.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw(&mut self, cfg: AdamW, matrix: bool, w: &Buffer, g: &Buffer, m: &Buffer, v: &Buffer, grad_scale: f32) {
        let n = w.len();
        for (b, what) in [(g, "g"), (m, "m"), (v, "v")] {
            check(b, n, &format!("adamw {what}"));
        }
        let decay = if matrix { cfg.weight_decay } else { 0.0 };
        let bc1 = 1.0 - cfg.beta1.powi(cfg.t);
        let bc2 = 1.0 - cfg.beta2.powi(cfg.t);
        let mut push = vec![n as u32];
        push.extend([cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, decay, bc1, bc2, grad_scale].map(f32::to_bits));
        self.run(&self.gpu.kernels.adamw, &[w, g, m, v], &push, flat_groups(n));
    }

    /// out [B, T, V]: out[b, t, ids[b, s]] = Σ a[b, t, s]; буферы индекса — из [`scatter_index`].
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_cols(
        &mut self,
        a: &Buffer,
        idx: (&Buffer, &Buffer, &Buffer, u32),
        b: usize,
        t: usize,
        s: usize,
        v: usize,
        out: &Buffer,
    ) {
        let (pos, starts, uid, rows_at) = idx;
        check(a, b * t * s, "scatter_cols a");
        check(out, b * t * v, "scatter_cols out");
        let push = [b as u32, t as u32, s as u32, v as u32, rows_at];
        self.run(&self.gpu.kernels.scatter_cols, &[a, pos, starts, uid, out], &push, row_groups(b * t));
    }

    /// da [B, T, S] (+)= g[b, t, ids[b, s]]; `ids` — буфер из `upload_u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_cols_grad(&mut self, g: &Buffer, ids: &Buffer, b: usize, t: usize, s: usize, v: usize, da: &Buffer, acc: bool) {
        let n = b * t * s;
        check(g, b * t * v, "scatter_cols_grad g");
        check(da, n, "scatter_cols_grad da");
        let push = [n as u32, t as u32, s as u32, v as u32, acc as u32];
        self.run(&self.gpu.kernels.scatter_cols_grad, &[g, ids, da], &push, flat_groups(n));
    }

    /// y = log(σ(gate) · softmax(z) + (1 − σ(gate)) · c + eps) по строкам z [rows, v].
    #[allow(clippy::too_many_arguments)]
    pub fn pointer_mix(&mut self, z: &Buffer, gate: &Buffer, c: &Buffer, rows: usize, v: usize, eps: f32, y: &Buffer) {
        check(z, rows * v, "pointer_mix z");
        check(gate, rows, "pointer_mix gate");
        check(c, rows * v, "pointer_mix c");
        check(y, rows * v, "pointer_mix y");
        let push = [rows as u32, v as u32, eps.to_bits()];
        self.run(&self.gpu.kernels.pointer_mix, &[z, gate, c, y], &push, row_groups(rows));
    }

    /// Градиенты pointer_mix по z, c и gate: `d` = (dz, dc, dgate).
    #[allow(clippy::too_many_arguments)]
    pub fn pointer_mix_grad(
        &mut self,
        gy: &Buffer,
        z: &Buffer,
        gate: &Buffer,
        c: &Buffer,
        rows: usize,
        v: usize,
        eps: f32,
        d: (&Buffer, &Buffer, &Buffer),
        acc: bool,
    ) {
        check(d.0, rows * v, "pointer_mix_grad dz");
        check(d.1, rows * v, "pointer_mix_grad dc");
        check(d.2, rows, "pointer_mix_grad dgate");
        let push = [rows as u32, v as u32, eps.to_bits(), acc as u32];
        self.run(&self.gpu.kernels.pointer_mix_grad, &[gy, z, gate, c, d.0, d.1, d.2], &push, row_groups(rows));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_strides() {
        // у осей, которых нет ни у кого (единицы спереди), шаг любой: координата там всегда 0
        assert_eq!(bstrides(&[2, 3], &[2, 3]), [6, 6, 3, 1]);
        assert_eq!(bstrides(&[3], &[4, 2, 3]), [3, 0, 0, 1]);
        assert_eq!(bstrides(&[4, 2, 1], &[4, 2, 3]), [8, 2, 1, 0]);
        assert_eq!(bstrides(&[1, 1], &[5, 5]), [1, 1, 0, 0]);
    }

    #[test]
    fn embedding_index_groups_rows_by_token() {
        let (starts, rows) = embedding_index(&[2, 0, 2, 1, 2], 4);
        assert_eq!(starts, vec![0, 1, 2, 5, 5]);
        assert_eq!(rows, vec![1, 3, 0, 2, 4]);
    }

    #[test]
    fn scatter_index_groups_positions_per_row() {
        // строка 0: токены 5 7 5, строка 1: 1 1 1
        let idx = scatter_index(&[5, 7, 5, 1, 1, 1], 2, 3);
        assert_eq!(idx.uid, vec![5, 7, 1]);
        assert_eq!(idx.pos, vec![0, 2, 1, 0, 1, 2]);
        assert_eq!(&idx.starts[..idx.rows_at as usize], &[0, 2, 3, 6]);
        assert_eq!(&idx.starts[idx.rows_at as usize..], &[0, 2, 3]);
    }
}

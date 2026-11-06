//! Операции над тензорами на видеокарте (через tl-gpu).
//!
//! Операции не выполняются сразу, а дописываются в общий пакет команд. Пакет уходит на
//! видеокарту, только когда процессору нужны данные (`data()`, `item()`, `grad()`) или когда
//! в нём набралось много запусков. Так шаг обучения целиком считается видеокартой без
//! лишних ожиданий. Загрузки данных — тоже команды пакета, все команды идут строго по
//! порядку, поэтому память тензора, который больше не нужен, сразу достаётся следующему.
//!
//! Если хотя бы один вход операции живёт на видеокарте, она выполняется там; входы из памяти
//! процессора (маска, таблицы RoPE) загружаются, и копия запоминается в самом тензоре.

use std::cell::RefCell;
use std::rc::Rc;

use tl_gpu::{Batch, Binary, Buffer, Gpu, Side, Unary};

use crate::shape::{broadcast_shape, numel};
use crate::tensor::{Op, Tensor};
use crate::IGNORE;

/// После стольких запусков пакет отправляется сам (больше 4096 в пакет не помещается).
const FLUSH_AT: usize = 4000;

struct Device {
    gpu: &'static Gpu,
    batch: Option<Batch<'static>>,
}

thread_local! {
    static DEVICE: RefCell<Option<Result<Device, String>>> = const { RefCell::new(None) };
}

fn with<R>(f: impl FnOnce(&mut Device) -> R) -> R {
    DEVICE.with(|d| {
        let mut d = d.borrow_mut();
        let dev = d.get_or_insert_with(|| {
            // видеокарта нужна до конца программы: проще отдать её навсегда, чем следить за порядком
            Gpu::new().map(|g| Device { gpu: Box::leak(Box::new(g)), batch: None })
        });
        match dev {
            Ok(dev) => f(dev),
            Err(e) => panic!("GPU is not available: {e}"),
        }
    })
}

/// Умножение матриц в fp16, где оно быстрее (см. `tl_gpu::Gpu::set_fp16`). Возвращает,
/// включено ли (без арифметики fp16 на видеокарте — нет).
pub fn set_fp16(on: bool) -> bool {
    with(|dev| dev.gpu.set_fp16(on))
}

/// Есть ли видеокарта; `Ok` — её название.
pub fn available() -> Result<String, String> {
    DEVICE.with(|d| {
        let mut d = d.borrow_mut();
        let dev = d.get_or_insert_with(|| {
            Gpu::new().map(|g| Device { gpu: Box::leak(Box::new(g)), batch: None })
        });
        dev.as_ref().map(|dev| dev.gpu.name().to_string()).map_err(Clone::clone)
    })
}

/// Счётчики видеокарты для поиска простоев (см. [`stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Отправок пакетов: каждая — ожидание процессором конца работы видеокарты.
    pub submits: u64,
    /// Запусков ядер.
    pub dispatches: u64,
    /// Сколько видеокарта считала (по её часам), с.
    pub gpu_secs: f64,
    /// Сколько процессор ждал отправленные пакеты, с (≥ gpu_secs).
    pub wait_secs: f64,
    /// Скачиваний данных в память процессора.
    pub downloads: u64,
    /// Новых выделений видеопамяти.
    pub allocations: u64,
}

thread_local! {
    static STATS: std::cell::Cell<Stats> = const { std::cell::Cell::new(Stats { submits: 0, dispatches: 0, gpu_secs: 0.0, wait_secs: 0.0, downloads: 0, allocations: 0 }) };
    /// Число выделений видеопамяти на момент [`reset_stats`].
    static ALLOC_BASE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn device_allocations() -> u64 {
    DEVICE.with(|d| match d.borrow().as_ref() {
        Some(Ok(dev)) => dev.gpu.allocations(),
        _ => 0,
    })
}

/// (выделено у драйвера, из них лежит в пуле без дела, пик занятого) байт видеопамяти.
pub fn memory() -> (u64, u64, u64) {
    DEVICE.with(|d| match d.borrow().as_ref() {
        Some(Ok(dev)) => (dev.gpu.allocated_bytes(), dev.gpu.pooled_bytes(), dev.gpu.peak_bytes()),
        _ => (0, 0, 0),
    })
}

/// Счётчики с начала программы (или с [`reset_stats`]).
pub fn stats() -> Stats {
    Stats { allocations: device_allocations() - ALLOC_BASE.with(|c| c.get()), ..STATS.with(|c| c.get()) }
}

pub fn reset_stats() {
    STATS.with(|c| c.set(Stats::default()));
    ALLOC_BASE.with(|c| c.set(device_allocations()));
    DEVICE.with(|d| {
        if let Some(Ok(dev)) = d.borrow().as_ref() {
            dev.gpu.reset_kernel_profile();
        }
    });
}

/// Время видеокарты по ядрам (нужна переменная `TL_GPU_PROFILE=1`): (имя, секунды, запуски).
pub fn kernel_profile() -> Vec<(&'static str, f64, u64)> {
    DEVICE.with(|d| match d.borrow().as_ref() {
        Some(Ok(dev)) => dev.gpu.kernel_profile(),
        _ => Vec::new(),
    })
}

fn count(f: impl FnOnce(&mut Stats)) {
    STATS.with(|c| {
        let mut s = c.get();
        f(&mut s);
        c.set(s);
    });
}

/// Отправляет записанные команды и ждёт их выполнения.
pub fn flush() {
    let pending = DEVICE.with(|d| {
        let mut d = d.borrow_mut();
        match d.as_mut() {
            Some(Ok(dev)) => dev.batch.take(),
            _ => None,
        }
    });
    if let Some(batch) = pending {
        let dispatches = batch.len() as u64;
        let t0 = std::time::Instant::now();
        let gpu = batch.submit();
        let wait = t0.elapsed().as_secs_f64();
        count(|s| {
            s.submits += 1;
            s.dispatches += dispatches;
            s.gpu_secs += gpu;
            s.wait_secs += wait;
        });
    }
}

/// Записывает команды `f` в текущий пакет.
fn record(f: impl FnOnce(&mut Batch<'static>)) {
    let full = with(|dev| dev.batch.as_ref().is_some_and(|b| b.len() >= FLUSH_AT));
    if full {
        flush();
    }
    with(|dev| {
        let gpu = dev.gpu;
        f(dev.batch.get_or_insert_with(|| gpu.batch()));
    });
}

/// Буфер из `n` чисел. Не хватает видеопамяти — отправляем пакет (его команды держат
/// буферы пула), отдаём простаивающий пул драйверу и пробуем ещё раз.
/// Какую долю видеопамяти можно занять (с буферами пула). Ближе к краю драйвер NVIDIA
/// не отказывает, а молча кладёт буферы в оперативную память: видеокарта загружена на 100%,
/// а работа идёт в десятки раз медленнее (medium с батчем 8 стоял на одном шаге 10 минут).
const VRAM_BUDGET: f64 = 0.85;

pub(crate) fn alloc(n: usize) -> Rc<Buffer> {
    let over = with(|dev| {
        let budget = (dev.gpu.vram_bytes() as f64 * VRAM_BUDGET) as u64;
        (dev.gpu.allocated_bytes() + 4 * n as u64 > budget).then_some(budget.saturating_sub(4 * n as u64))
    });
    if let Some(target) = over {
        // свободные буферы пула отдаём драйверу; пакет сначала отправляем: его команды их держат
        flush();
        with(|dev| {
            let before = dev.gpu.allocated_bytes();
            dev.gpu.release_to(target);
            if std::env::var("TL_GPU_DEBUG").is_ok_and(|v| v == "budget") {
                eprintln!("gpu budget: {} -> {} MB (target {} MB, need {} MB)", before >> 20, dev.gpu.allocated_bytes() >> 20, target >> 20, (4 * n) >> 20);
            }
        });
    }
    if let Ok(b) = with(|dev| dev.gpu.try_alloc(n)) {
        return Rc::new(b);
    }
    flush();
    if std::env::var("TL_GPU_DEBUG").is_ok() {
        eprintln!("gpu: out of memory for {n} floats, freeing the pool");
    }
    with(|dev| {
        dev.gpu.trim();
        Rc::new(dev.gpu.try_alloc(n).unwrap_or_else(|e| panic!("{e}: the model or batch is too big for this GPU")))
    })
}

pub(crate) fn upload(data: &[f32]) -> Rc<Buffer> {
    let b = alloc(data.len());
    record(|r| r.upload(data, &b));
    b
}

fn upload_u32(data: &[u32]) -> Rc<Buffer> {
    let bits: Vec<f32> = data.iter().map(|&u| f32::from_bits(u)).collect();
    upload(&bits)
}

fn upload_ids(ids: &[usize]) -> Rc<Buffer> {
    let ids: Vec<u32> = ids.iter().map(|&i| if i == IGNORE { tl_gpu::IGNORE } else { i as u32 }).collect();
    upload_u32(&ids)
}

pub(crate) fn download(buf: &Buffer) -> Vec<f32> {
    flush();
    count(|s| s.downloads += 1);
    buf.download()
}

pub(crate) fn any(ts: &[&Tensor]) -> bool {
    ts.iter().any(|t| t.is_gpu())
}

/// Буфер с данными тензора. Тензор процессора загружается, копия запоминается.
fn buf(t: &Tensor) -> Rc<Buffer> {
    if let Some(b) = t.0.gpu.borrow().as_ref() {
        return b.clone();
    }
    assert!(!t.is_gpu(), "data of a GPU tensor was released: its only user did not need it");
    let b = upload(&t.0.data.borrow());
    *t.0.gpu.borrow_mut() = Some(b.clone());
    b
}

pub(crate) fn scale_in_place(g: &Rc<Buffer>, s: f32) {
    record(|r| r.unary(Unary::MulScalar(s), g, g));
}

pub(crate) fn sum_squares(g: &Rc<Buffer>) -> f32 {
    sum_squares_all(std::slice::from_ref(g))
}

/// Σ квадратов всех буферов одной синхронизацией: каждая сумма — в свою ячейку,
/// ячейки — в одно число, скачивается только оно.
pub(crate) fn sum_squares_all(grads: &[Rc<Buffer>]) -> f32 {
    if grads.is_empty() {
        return 0.0;
    }
    // длинный градиент — частями (до 64 строк), у каждой своя группа: одной группой на
    // миллионы чисел норма занимала 2% шага medium
    let parts: Vec<usize> = grads
        .iter()
        .map(|g| [64, 32, 16, 8, 4, 2].into_iter().find(|&p| g.len() % p == 0 && g.len() / p >= 4096).unwrap_or(1))
        .collect();
    let n: usize = parts.iter().sum();
    let (cells, total) = (alloc(n), alloc(1));
    record(|r| {
        let mut off = 0;
        for (g, &p) in grads.iter().zip(&parts) {
            r.sum_squares(g, p, g.len() / p, &cells, off);
            off += p;
        }
        r.sum_rows(&cells, 1, n, &total);
    });
    download(&total)[0]
}

pub(crate) fn adamw(w: &Tensor, m: &Tensor, v: &Tensor, cfg: tl_gpu::AdamW) {
    let Some(g) = w.0.grad_gpu.borrow().clone() else { return };
    let (bw, bm, bv) = (buf(w), buf(m), buf(v));
    record(|r| r.adamw(cfg, w.ndim() >= 2, &bw, &g, &bm, &bv, 1.0));
    for t in [w, m, v] {
        t.0.host_ok.set(false);
    }
}

// ---------------------------------------------------------------------------
// прямой проход
// ---------------------------------------------------------------------------

pub(crate) fn binary(a: &Tensor, b: &Tensor, kind: Binary, op: Op) -> Tensor {
    let shape = broadcast_shape(a.shape(), b.shape());
    let (ba, bb, out) = (buf(a), buf(b), alloc(numel(&shape)));
    record(|r| {
        r.binary(kind, &ba, a.shape(), &bb, b.shape(), &out);
    });
    Tensor::from_gpu_op(out, shape, op)
}

pub(crate) fn unary(x: &Tensor, kind: Unary, op: Op) -> Tensor {
    let (bx, out) = (buf(x), alloc(x.numel()));
    record(|r| r.unary(kind, &bx, &out));
    Tensor::from_gpu_op(out, x.shape().to_vec(), op)
}

/// Размеры умножения [.., m, k] × [.., k, n]: (batch, b_batch, m, k, n) — как в ops.rs.
fn matmul_dims(sa: &[usize], sb: &[usize]) -> (usize, usize, usize, usize, usize) {
    let (na, nb) = (sa.len(), sb.len());
    (numel(&sa[..na - 2]), numel(&sb[..nb - 2]), sa[na - 2], sa[na - 1], sb[nb - 1])
}

pub(crate) fn matmul(a: &Tensor, b: &Tensor, shape: Vec<usize>) -> Tensor {
    let (batch, b_batch, m, k, n) = matmul_dims(a.shape(), b.shape());
    let (ba, bb, out) = (buf(a), buf(b), alloc(batch * m * n));
    record(|r| {
        if b_batch == 1 {
            // B общая (веса слоя): весь батч — одна матрица [batch·m, k]
            r.gemm(&ba, false, &bb, false, &out, batch * m, k, n, false);
        } else {
            r.gemm_batched(&ba, false, &bb, false, &out, batch, m, k, n, false);
        }
    });
    Tensor::from_gpu_op(out, shape, Op::MatMul(a.clone(), b.clone()))
}

/// a · bᵀ без копии bᵀ: ядро читает b транспонированной. Без градиента.
pub(crate) fn matmul_t(a: &Tensor, b: &Tensor, shape: Vec<usize>) -> Tensor {
    let (na, nb) = (a.ndim(), b.ndim());
    let (batch, b_batch) = (numel(&a.shape()[..na - 2]), numel(&b.shape()[..nb - 2]));
    let (m, k, n) = (a.shape()[na - 2], a.shape()[na - 1], b.shape()[nb - 2]);
    let (ba, bb, out) = (buf(a), buf(b), alloc(batch * m * n));
    record(|r| {
        if b_batch == 1 {
            r.gemm(&ba, false, &bb, true, &out, batch * m, k, n, false);
        } else {
            r.gemm_batched(&ba, false, &bb, true, &out, batch, m, k, n, false);
        }
    });
    Tensor::from_gpu_op(out, shape, Op::Leaf)
}

/// Отпускает буфер входа `x`, который новой операции не нужен для обратного прохода, —
/// если `x` временный: кроме `owners` ссылок, взятых новой операцией, и ссылки вызывающего
/// на него никто не ссылается, значит, его данные больше никто не прочтёт. Свой выход
/// не должен быть нужен и обратному шагу самого `x` (как у exp или softmax).
/// Так в модели сразу освобождаются матрицы q·kᵀ [B, H, T, T] и выходы проекций до permute.
fn release_consumed(x: &Tensor, owners: usize) {
    let own_output_unused = matches!(
        x.0.op,
        Op::MatMul(..)
            | Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::Div(..)
            | Op::Reshape(_)
            | Op::Permute(..)
            | Op::Transpose(_)
            | Op::Embedding(..)
    );
    if own_output_unused && Rc::strong_count(&x.0) == 1 + owners {
        *x.0.gpu.borrow_mut() = None;
    }
}

fn swap_last2(nd: usize) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..nd).collect();
    perm.swap(nd - 2, nd - 1);
    perm
}

/// `op` уже держит ссылку на `x` (Permute или Transpose).
pub(crate) fn permute(x: &Tensor, perm: &[usize], shape: Vec<usize>, op: Op) -> Tensor {
    let (bx, out) = (buf(x), alloc(x.numel()));
    record(|r| r.permute(&bx, x.shape(), perm, &out, false));
    release_consumed(x, 1);
    Tensor::from_gpu_op(out, shape, op)
}

pub(crate) fn transpose(x: &Tensor, shape: Vec<usize>) -> Tensor {
    permute(x, &swap_last2(x.ndim()), shape, Op::Transpose(x.clone()))
}

/// Тот же буфер, другая форма: данные тензора не меняются, копировать нечего.
pub(crate) fn reshape(x: &Tensor, shape: Vec<usize>) -> Tensor {
    let b = buf(x);
    release_consumed(x, 0); // буфер живёт дальше в результате
    Tensor::from_gpu_op(b, shape, Op::Reshape(x.clone()))
}

pub(crate) fn sum_rows(x: &Tensor, d: usize, shape: Vec<usize>, op: Op) -> Tensor {
    let rows = x.numel() / d;
    let (bx, out) = (buf(x), alloc(rows));
    record(|r| r.sum_rows(&bx, rows, d, &out));
    release_consumed(x, 1); // `op` (Sum или SumLast) уже держит ссылку на x
    Tensor::from_gpu_op(out, shape, op)
}

pub(crate) fn softmax(x: &Tensor) -> Tensor {
    let d = *x.shape().last().unwrap();
    let (bx, out) = (buf(x), alloc(x.numel()));
    record(|r| r.softmax(&bx, x.numel() / d, d, &out));
    release_consumed(x, 0);
    Tensor::from_gpu_op(out, x.shape().to_vec(), Op::Softmax(x.clone()))
}

pub(crate) fn causal_softmax(x: &Tensor, scale: f32) -> Tensor {
    let t = *x.shape().last().unwrap();
    let (bx, out) = (buf(x), alloc(x.numel()));
    record(|r| r.causal_softmax(&bx, x.numel() / t, t, scale, &out));
    release_consumed(x, 0);
    Tensor::from_gpu_op(out, x.shape().to_vec(), Op::CausalSoftmax(x.clone(), scale))
}

pub(crate) fn cross_entropy(x: &Tensor, targets: &[usize]) -> Tensor {
    let (n, v) = (x.shape()[0], x.shape()[1]);
    let counted = targets.iter().filter(|&&t| t != IGNORE).count();
    let (bx, bt) = (buf(x), upload_ids(targets));
    let (lse, rows, total, out) = (alloc(n), alloc(n), alloc(1), alloc(1));
    record(|r| {
        r.cross_entropy(&bx, &bt, n, v, &lse, &rows);
        r.sum_rows(&rows, 1, n, &total);
        r.unary(Unary::MulScalar(1.0 / counted.max(1) as f32), &total, &out);
    });
    let lse = Tensor::from_gpu_op(lse, vec![n], Op::Leaf);
    Tensor::from_gpu_op(out, vec![1], Op::CrossEntropy(x.clone(), targets.to_vec(), lse))
}

pub(crate) fn embedding(w: &Tensor, ids: &[usize]) -> Tensor {
    let d = w.shape()[1];
    let (bw, bi, out) = (buf(w), upload_ids(ids), alloc(ids.len() * d));
    record(|r| r.embedding(&bw, &bi, d, &out));
    Tensor::from_gpu_op(out, vec![ids.len(), d], Op::Embedding(w.clone(), ids.to_vec()))
}

pub(crate) fn scatter_cols(a: &Tensor, ids: &[usize], v: usize) -> Tensor {
    let (b, t, s) = (a.shape()[0], a.shape()[1], a.shape()[2]);
    let idx = tl_gpu::scatter_index(ids, b, s);
    let (ba, pos, starts, uid, out) =
        (buf(a), upload_u32(&idx.pos), upload_u32(&idx.starts), upload_u32(&idx.uid), alloc(b * t * v));
    record(|r| {
        r.scatter_cols(&ba, (&pos, &starts, &uid, idx.rows_at), b, t, s, v, &out);
    });
    Tensor::from_gpu_op(out, vec![b, t, v], Op::ScatterCols(a.clone(), ids.to_vec()))
}

pub(crate) fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f32) -> Tensor {
    let d = *x.shape().last().unwrap();
    let rows = x.numel() / d;
    let (bx, bw, out, inv) = (buf(x), buf(gamma), alloc(x.numel()), alloc(rows));
    record(|r| r.rms_norm(&bx, &bw, rows, d, eps, &out, &inv));
    let inv = Tensor::from_gpu_op(inv, vec![rows], Op::Leaf);
    Tensor::from_gpu_op(out, x.shape().to_vec(), Op::RmsNorm(x.clone(), gamma.clone(), inv))
}

pub(crate) fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
    let d = *x.shape().last().unwrap();
    let (bx, bc, bs, out) = (buf(x), buf(cos), buf(sin), alloc(x.numel()));
    record(|r| r.rope(&bx, &bc, &bs, x.numel(), d, cos.numel(), None, false, &out, false));
    Tensor::from_gpu_op(out, x.shape().to_vec(), Op::Rope(x.clone(), cos.clone(), sin.clone(), false))
}

pub(crate) fn rope_heads(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
    let s = x.shape();
    let (b, t, h, d) = (s[0], s[1], s[2], s[3]);
    let (bx, bc, bs, out) = (buf(x), buf(cos), buf(sin), alloc(x.numel()));
    record(|r| r.rope(&bx, &bc, &bs, x.numel(), d, cos.numel(), Some((h, t)), false, &out, false));
    Tensor::from_gpu_op(out, vec![b, h, t, d], Op::Rope(x.clone(), cos.clone(), sin.clone(), true))
}

pub(crate) fn silu_mul(a: &Tensor, b: &Tensor) -> Tensor {
    let (ba, bb, out) = (buf(a), buf(b), alloc(a.numel()));
    record(|r| r.silu_mul(&ba, &bb, &ba, a.numel(), 0, &out, false));
    Tensor::from_gpu_op(out, a.shape().to_vec(), Op::SiluMul(a.clone(), b.clone()))
}

/// См. [`Tensor::attn_decode`].
pub(crate) fn attn_decode(q: &Tensor, k: &Tensor, v: &Tensor, pos: &[usize], scale: f32) -> Tensor {
    let (b, h_kv, t, d) = (k.shape()[0], k.shape()[1], k.shape()[2], k.shape()[3]);
    let h_q = q.shape()[1];
    let p: Vec<u32> = pos.iter().map(|&p| p as u32).collect();
    let (bq, bk, bv, bp, out) = (buf(q), buf(k), buf(v), upload_u32(&p), alloc(b * h_q * d));
    record(|r| r.attn_decode(&bq, &bk, &bv, &bp, b, h_q, h_kv, t, d, scale, &out));
    Tensor::from_gpu_op(out, q.shape().to_vec(), Op::Leaf)
}

/// См. [`Tensor::flash_attn_causal`].
pub(crate) fn flash_attn_causal(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Tensor {
    let (b, h_q, t, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let h_kv = k.shape()[1];
    let (bq, bk, bv, out) = (buf(q), buf(k), buf(v), alloc(b * h_q * t * d));
    record(|r| r.flash_attn_causal(&bq, &bk, &bv, b, h_q, h_kv, t, d, scale, &out));
    Tensor::from_gpu_op(out, q.shape().to_vec(), Op::FlashAttnCausal(q.clone(), k.clone(), v.clone(), scale))
}

/// См. [`Tensor::repeat_kv`].
pub(crate) fn repeat_kv(x: &Tensor, groups: usize) -> Tensor {
    let (b, h_kv, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (bx, out) = (buf(x), alloc(b * h_kv * groups * t * d));
    let block = t * d;
    let n = b * h_kv * groups * block;
    record(|r| r.repeat_kv(&bx, n, block, groups, &out));
    Tensor::from_gpu_op(out, vec![b, h_kv * groups, t, d], Op::RepeatKv(x.clone(), groups))
}

/// См. [`Tensor::write_rows`]: dst [N, H, T, D] на видеокарте, src [n, H, t, D].
pub(crate) fn write_rows(dst: &Tensor, src: &Tensor, rows: &[usize], starts: &[usize]) {
    let (n, h, t, d) = (src.shape()[0], src.shape()[1], src.shape()[2], src.shape()[3]);
    let at: Vec<u32> = rows.iter().zip(starts).flat_map(|(&r, &s)| [r as u32, s as u32]).collect();
    let (bd, bs, ba) = (buf(dst), buf(src), upload_u32(&at));
    let dst_t = dst.shape()[2];
    record(|r| r.write_rows(&bd, &bs, &ba, n, h, t, d, dst_t));
    dst.0.host_ok.set(false);
}

pub(crate) fn pointer_mix(z: &Tensor, gate: &Tensor, copy: &Tensor, eps: f32) -> Tensor {
    let v = *z.shape().last().unwrap();
    let rows = z.numel() / v;
    let (bz, bg, bc, out) = (buf(z), buf(gate), buf(copy), alloc(z.numel()));
    record(|r| r.pointer_mix(&bz, &bg, &bc, rows, v, eps, &out));
    Tensor::from_gpu_op(out, z.shape().to_vec(), Op::PointerMix(z.clone(), gate.clone(), copy.clone(), eps))
}

// ---------------------------------------------------------------------------
// обратный проход
// ---------------------------------------------------------------------------

/// Куда писать градиент входа: в его буфер (`acc` — прибавлять к уже накопленному)
/// или, если вход живёт в памяти процессора, во временный буфер с копированием потом.
struct Slot {
    buf: Rc<Buffer>,
    acc: bool,
    cpu: Option<Tensor>,
}

fn slot(p: &Tensor) -> Option<Slot> {
    if !p.requires_grad() {
        return None;
    }
    if !p.is_gpu() {
        return Some(Slot { buf: alloc(p.numel()), acc: false, cpu: Some(p.clone()) });
    }
    let mut gg = p.0.grad_gpu.borrow_mut();
    Some(match gg.as_ref() {
        Some(b) => Slot { buf: b.clone(), acc: true, cpu: None },
        None => {
            let b = alloc(p.numel());
            *gg = Some(b.clone());
            Slot { buf: b, acc: false, cpu: None }
        }
    })
}

impl Slot {
    fn done(self) {
        if let Some(p) = self.cpu {
            p.accum_grad(&download(&self.buf));
        }
    }
}

/// Прибавляет буфер к градиенту тензора на видеокарте.
pub(crate) fn accum_grad(t: &Tensor, add: &Rc<Buffer>) {
    if let Some(s) = slot(t) {
        record(|r| r.permute(add, &[add.len()], &[0], &s.buf, s.acc));
        s.done();
    }
}

fn unary_kind(op: &Op) -> Option<(Unary, &Tensor)> {
    Some(match op {
        Op::Neg(a) => (Unary::Neg, a),
        Op::MulScalar(a, s) => (Unary::MulScalar(*s), a),
        Op::AddScalar(a) => (Unary::AddScalar(0.0), a),
        Op::Pow(a, p) => (Unary::Pow(*p), a),
        Op::Exp(a) => (Unary::Exp, a),
        Op::Log(a) => (Unary::Log, a),
        Op::Tanh(a) => (Unary::Tanh, a),
        Op::Relu(a) => (Unary::Relu, a),
        Op::Gelu(a) => (Unary::Gelu, a),
        Op::Silu(a) => (Unary::Silu, a),
        _ => return None,
    })
}

pub(crate) fn backward_step(t: &Tensor) {
    let Some(g) = t.0.grad_gpu.borrow().clone() else { return };
    // свой выход нужен не всем обратным шагам (а у некоторых тензоров он уже отпущен)
    let y = || buf(t);
    let op = &t.0.op;
    if let Some((kind, a)) = unary_kind(op) {
        if let Some(s) = slot(a) {
            let (x, y) = (buf(a), y());
            record(|r| r.unary_grad(kind, &g, &x, &y, &s.buf, s.acc));
            s.done();
        }
        return;
    }
    match op {
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
            let kind = match op {
                Op::Add(..) => Binary::Add,
                Op::Sub(..) => Binary::Sub,
                Op::Mul(..) => Binary::Mul,
                _ => Binary::Div,
            };
            let (ba, bb) = (buf(a), buf(b));
            for (side, p) in [(Side::A, a), (Side::B, b)] {
                if let Some(s) = slot(p) {
                    record(|r| {
                        r.binary_grad(kind, side, &g, &ba, a.shape(), &bb, b.shape(), &s.buf, s.acc)
                    });
                    s.done();
                }
            }
        }
        Op::MatMul(a, b) => {
            let (batch, b_batch, m, k, n) = matmul_dims(a.shape(), b.shape());
            let (ba, bb) = (buf(a), buf(b));
            if let Some(s) = slot(a) {
                // dA = dC · Bᵀ
                record(|r| {
                    if b_batch == 1 {
                        r.gemm(&g, false, &bb, true, &s.buf, batch * m, n, k, s.acc);
                    } else {
                        r.gemm_batched(&g, false, &bb, true, &s.buf, batch, m, n, k, s.acc);
                    }
                });
                s.done();
            }
            if let Some(s) = slot(b) {
                // dB = Aᵀ · dC; общая для батча B получает сумму по батчу — одно умножение
                record(|r| {
                    if b_batch == 1 {
                        r.gemm(&ba, true, &g, false, &s.buf, k, batch * m, n, s.acc);
                    } else {
                        r.gemm_batched(&ba, true, &g, false, &s.buf, batch, k, m, n, s.acc);
                    }
                });
                s.done();
            }
        }
        Op::Transpose(a) => {
            if let Some(s) = slot(a) {
                record(|r| r.permute(&g, t.shape(), &swap_last2(t.ndim()), &s.buf, s.acc));
                s.done();
            }
        }
        Op::Reshape(a) => {
            if a.requires_grad() && a.is_gpu() && a.0.grad_gpu.borrow().is_none() {
                // градиент тот же, только другой формы: отдаём буфер без копирования
                *a.0.grad_gpu.borrow_mut() = Some(g);
            } else if let Some(s) = slot(a) {
                record(|r| r.permute(&g, &[g.len()], &[0], &s.buf, s.acc));
                s.done();
            }
        }
        Op::Permute(a, perm) => {
            if let Some(s) = slot(a) {
                let mut inv = vec![0usize; perm.len()];
                for (i, &p) in perm.iter().enumerate() {
                    inv[p] = i;
                }
                record(|r| r.permute(&g, t.shape(), &inv, &s.buf, s.acc));
                s.done();
            }
        }
        Op::Sum(a) | Op::SumLast(a) => {
            if let Some(s) = slot(a) {
                let d = if matches!(op, Op::Sum(_)) { a.numel() } else { *a.shape().last().unwrap() };
                record(|r| r.expand_rows(&g, a.numel(), d, &s.buf, s.acc));
                s.done();
            }
        }
        Op::Softmax(a) => {
            if let Some(s) = slot(a) {
                let d = *a.shape().last().unwrap();
                let y = y();
                record(|r| r.softmax_grad(&g, &y, a.numel() / d, d, &s.buf, s.acc));
                s.done();
            }
        }
        Op::RmsNorm(x, gamma, inv) => {
            let d = *x.shape().last().unwrap();
            let rows = x.numel() / d;
            let (bx, bw, bi) = (buf(x), buf(gamma), buf(inv));
            let (sx, sw) = (slot(x), slot(gamma));
            record(|r| {
                let dx = sx.as_ref().map(|s| (&*s.buf, s.acc));
                let dw = sw.as_ref().map(|s| (&*s.buf, s.acc));
                r.rms_norm_grad(&g, &bx, &bw, &bi, rows, d, dx, dw);
            });
            sx.into_iter().chain(sw).for_each(Slot::done);
        }
        Op::Rope(x, cos, sin, heads) => {
            if let Some(s) = slot(x) {
                let d = *x.shape().last().unwrap();
                let hd = heads.then(|| (x.shape()[2], x.shape()[1]));
                let (bc, bs) = (buf(cos), buf(sin));
                record(|r| r.rope(&g, &bc, &bs, x.numel(), d, cos.numel(), hd, true, &s.buf, s.acc));
                s.done();
            }
        }
        Op::SiluMul(a, b) => {
            let (ba, bb) = (buf(a), buf(b));
            match (slot(a), slot(b)) {
                // обычно нужны оба (SwiGLU) — одним проходом
                (Some(sa), Some(sb)) => {
                    record(|r| r.silu_mul_grad(&ba, &bb, &g, a.numel(), (&sa.buf, sa.acc), (&sb.buf, sb.acc)));
                    sa.done();
                    sb.done();
                }
                (sa, sb) => {
                    for (mode, s) in [(1u32, sa), (2, sb)] {
                        if let Some(s) = s {
                            record(|r| r.silu_mul(&ba, &bb, &g, a.numel(), mode, &s.buf, s.acc));
                            s.done();
                        }
                    }
                }
            }
        }
        Op::CausalSoftmax(a, scale) => {
            if let Some(s) = slot(a) {
                let d = *a.shape().last().unwrap();
                let y = y();
                record(|r| r.causal_softmax_grad(&g, &y, a.numel() / d, d, *scale, &s.buf, s.acc));
                s.done();
            }
        }
        Op::CrossEntropy(a, targets, lse) => {
            if let Some(s) = slot(a) {
                let (n, v) = (a.shape()[0], a.shape()[1]);
                let counted = targets.iter().filter(|&&t| t != IGNORE).count();
                let (bx, bt, bl) = (buf(a), upload_ids(targets), buf(lse));
                record(|r| {
                    r.cross_entropy_grad(&bx, &bt, &bl, &g, n, v, counted, &s.buf, s.acc)
                });
                s.done();
            }
        }
        Op::Embedding(w, ids) => {
            if let Some(s) = slot(w) {
                let (vocab, d) = (w.shape()[0], w.shape()[1]);
                let (starts, rows) = tl_gpu::embedding_index(ids, vocab);
                let (bs, br) = (upload_u32(&starts), upload_u32(&rows));
                record(|r| r.embedding_grad(&g, &bs, &br, d, &s.buf, s.acc));
                s.done();
            }
        }
        Op::ScatterCols(a, ids) => {
            if let Some(s) = slot(a) {
                let (b, tt, ss) = (a.shape()[0], a.shape()[1], a.shape()[2]);
                let v = t.shape()[2];
                let bi = upload_ids(ids);
                record(|r| r.scatter_cols_grad(&g, &bi, b, tt, ss, v, &s.buf, s.acc));
                s.done();
            }
        }
        Op::RepeatKv(a, groups) => {
            if let Some(s) = slot(a) {
                let (_b, _h_kv, t, d) = (a.shape()[0], a.shape()[1], a.shape()[2], a.shape()[3]);
                let block = t * d;
                let n = a.numel();
                let groups = *groups;
                record(|r| r.repeat_kv_grad(&g, n, block, groups, &s.buf, s.acc));
                s.done();
            }
        }
        Op::FlashAttnCausal(q, k, v, scale) => {
            let (b, h_q, t_len, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
            let h_kv = k.shape()[1];
            let (bq, bk, bv, bo) = (buf(q), buf(k), buf(v), y());
            let (sq, sk, sv) = (slot(q), slot(k), slot(v));
            if sq.is_none() && sk.is_none() && sv.is_none() {
                return;
            }
            let (dq_tmp, dk_tmp, dv_tmp) = (alloc(q.numel()), alloc(k.numel()), alloc(v.numel()));

            record(|r| {
                r.fill(&dk_tmp, 0.0);
                r.fill(&dv_tmp, 0.0);
                r.flash_attn_causal_grad(
                    &bq, &bk, &bv, &bo, &g, b, h_q, h_kv, t_len, d, *scale, &dq_tmp, &dk_tmp, &dv_tmp,
                );
                if let Some(s) = &sq {
                    r.permute(&dq_tmp, &[dq_tmp.len()], &[0], &s.buf, s.acc);
                }
                if let Some(s) = &sk {
                    r.permute(&dk_tmp, &[dk_tmp.len()], &[0], &s.buf, s.acc);
                }
                if let Some(s) = &sv {
                    r.permute(&dv_tmp, &[dv_tmp.len()], &[0], &s.buf, s.acc);
                }
            });
            sq.into_iter().chain(sk).chain(sv).for_each(Slot::done);
        }
        Op::PointerMix(z, gate, c, eps) => {
            let v = *z.shape().last().unwrap();
            let rows = z.numel() / v;
            // ядро пишет все три градиента с одним `acc`: недостающие — во временные буферы,
            // свежие при acc = true сначала обнуляются
            let slots: Vec<Slot> = [(z, v), (gate, 1), (c, v)]
                .into_iter()
                .map(|(p, w)| slot(p).unwrap_or_else(|| Slot { buf: alloc(rows * w), acc: false, cpu: None }))
                .collect();
            let acc = slots.iter().any(|s| s.acc);
            let (bz, bg, bc) = (buf(z), buf(gate), buf(c));
            record(|r| {
                if acc {
                    for s in slots.iter().filter(|s| !s.acc) {
                        r.fill(&s.buf, 0.0);
                    }
                }
                let d = (&*slots[0].buf, &*slots[2].buf, &*slots[1].buf);
                r.pointer_mix_grad(&g, &bz, &bg, &bc, rows, v, *eps, d, acc);
            });
            slots.into_iter().for_each(Slot::done);
        }
        Op::SliceRows(a, start, len) => {
            if a.requires_grad() {
                let g_vec = download(&g);
                let row_size = a.numel() / a.shape()[0];
                let s = *start * row_size;
                let e = (*start + *len) * row_size;
                let mut full_g = vec![0.0f32; a.numel()];
                full_g[s..e].copy_from_slice(&g_vec);
                if let Some(s_slot) = slot(a) {
                    let buf_up = upload(&full_g);
                    record(|r| r.add(&s_slot.buf, &buf_up, &s_slot.buf));
                    s_slot.done();
                } else {
                    a.accum_grad(&full_g);
                }
            }
        }
        Op::Leaf => {}
        _ => unreachable!("unary ops are handled above"),
    }
}

//! Каждая операция сверяется с autograd из tl-tensor: прямой проход — с результатом,
//! обратный — с градиентами входов при случайном градиенте выхода g
//! (на CPU: loss = Σ y ⊙ g, тогда ∂loss/∂y = g).

use tl_gpu::{embedding_index, scatter_index, AdamW, Binary, Gpu, Side, Unary, IGNORE};
use tl_tensor::{Rng, Tensor};

fn gpu() -> Option<Gpu> {
    Gpu::new()
        .map_err(|e| {
            // TL_GPU_REQUIRE=1 (проверка на облачной машине): нет GPU — ошибка, а не пропуск
            assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
            eprintln!("skipping: {e}")
        })
        .ok()
}

fn random(n: usize, rng: &mut Rng, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| lo + (hi - lo) * rng.next_f32()).collect()
}

#[track_caller]
fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-5 + 1e-4 * w.abs();
        assert!((g - w).abs() <= tol, "{what}[{i}]: gpu {g}, cpu {w}");
    }
}

type UnaryCase = (Unary, fn(&Tensor) -> Tensor, f32, f32);
type BinaryCase = (Binary, fn(&Tensor, &Tensor) -> Tensor);

/// Градиенты CPU-входов при ∂loss/∂y = g.
fn backward_with(y: &Tensor, g: &[f32]) {
    (y * &Tensor::from_vec(g.to_vec(), y.shape())).sum().backward();
}

#[test]
fn unary_ops_and_grads() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(1);
    let n = 1000;
    let ops: [UnaryCase; 10] = [
        (Unary::Neg, |x| x.neg(), -3.0, 3.0),
        (Unary::MulScalar(-1.5), |x| x.mul_scalar(-1.5), -3.0, 3.0),
        (Unary::AddScalar(0.25), |x| x.add_scalar(0.25), -3.0, 3.0),
        (Unary::Pow(-0.5), |x| x.powf(-0.5), 0.1, 3.0),
        (Unary::Exp, |x| x.exp(), -5.0, 5.0),
        (Unary::Log, |x| x.log(), 0.05, 5.0),
        (Unary::Tanh, |x| x.tanh(), -12.0, 12.0),
        (Unary::Relu, |x| x.relu(), -3.0, 3.0),
        (Unary::Gelu, |x| x.gelu(), -6.0, 6.0),
        (Unary::Silu, |x| x.silu(), -12.0, 12.0),
    ];
    for (op, cpu, lo, hi) in ops {
        let xs = random(n, &mut rng, lo, hi);
        let g = random(n, &mut rng, -1.0, 1.0);
        let x = Tensor::param(xs.clone(), &[n]);
        let y = cpu(&x);
        backward_with(&y, &g);

        let (gx, gy, gg) = (gpu.upload(&xs), gpu.alloc(n), gpu.upload(&g));
        let dx = gpu.upload(&vec![1.0; n]); // проверяем и прибавление
        let mut b = gpu.batch();
        b.unary(op, &gx, &gy);
        b.unary_grad(op, &gg, &gx, &gy, &dx, true);
        b.submit();
        close(&gy.download(), &y.to_vec(), &format!("{op:?}"));
        let want: Vec<f32> = x.grad().unwrap().iter().map(|v| v + 1.0).collect();
        close(&dx.download(), &want, &format!("{op:?} grad"));
    }
}

#[test]
fn binary_ops_with_broadcasting() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(2);
    let shapes: [(&[usize], &[usize]); 10] = [
        (&[2, 3, 4], &[2, 3, 4]),
        (&[2, 3, 4], &[4]),       // gamma
        (&[2, 3, 1], &[2, 3, 4]), // inv_rms
        (&[3, 4], &[2, 3, 4]),
        (&[2, 2, 4, 4], &[4, 4]), // маска внимания
        (&[1], &[5]),
        (&[2, 1, 4], &[3, 1]),    // растянуты оба
        // сумма по многим строкам — ядро binary_grad_red (больше 256 строк — несколько проходов группы)
        (&[300, 8], &[8]),
        (&[4, 70, 1], &[4, 70, 6]),
        (&[3, 1, 5], &[3, 90, 5]),
    ];
    let ops: [BinaryCase; 4] =
        [(Binary::Add, |a, b| a + b), (Binary::Sub, |a, b| a - b), (Binary::Mul, |a, b| a * b), (Binary::Div, |a, b| a / b)];
    for (sa, sb) in shapes {
        for (op, cpu) in ops {
            let na: usize = sa.iter().product();
            let nb: usize = sb.iter().product();
            let (av, bv) = (random(na, &mut rng, -2.0, 2.0), random(nb, &mut rng, 0.5, 2.0));
            let (a, b) = (Tensor::param(av.clone(), sa), Tensor::param(bv.clone(), sb));
            let y = cpu(&a, &b);
            let g = random(y.numel(), &mut rng, -1.0, 1.0);
            backward_with(&y, &g);

            let (ga, gb, gg) = (gpu.upload(&av), gpu.upload(&bv), gpu.upload(&g));
            let (out, da, db) = (gpu.alloc(y.numel()), gpu.alloc(na), gpu.alloc(nb));
            let mut batch = gpu.batch();
            let shape = batch.binary(op, &ga, sa, &gb, sb, &out);
            batch.binary_grad(op, Side::A, &gg, &ga, sa, &gb, sb, &da, false);
            batch.binary_grad(op, Side::B, &gg, &ga, sa, &gb, sb, &db, false);
            batch.submit();
            let what = format!("{op:?} {sa:?} {sb:?}");
            assert_eq!(shape, y.shape(), "{what}: shape");
            close(&out.download(), &y.to_vec(), &what);
            close(&da.download(), &a.grad().unwrap(), &format!("{what} da"));
            close(&db.download(), &b.grad().unwrap(), &format!("{what} db"));
        }
    }
}

#[test]
fn permute_and_its_inverse() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(3);
    let shape = [2, 3, 4, 5];
    for perm in [[0, 2, 1, 3], [2, 0, 3, 1], [0, 1, 3, 2]] {
        let xs = random(120, &mut rng, -1.0, 1.0);
        let x = Tensor::param(xs.clone(), &shape);
        let y = x.permute(&perm);
        let g = random(120, &mut rng, -1.0, 1.0);
        backward_with(&y, &g);

        let mut inv = [0; 4];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        let (gx, gy, gg, dx) = (gpu.upload(&xs), gpu.alloc(120), gpu.upload(&g), gpu.alloc(120));
        let mut b = gpu.batch();
        b.permute(&gx, &shape, &perm, &gy, false);
        b.permute(&gg, y.shape(), &inv, &dx, false);
        b.submit();
        close(&gy.download(), &y.to_vec(), &format!("permute {perm:?}"));
        close(&dx.download(), &x.grad().unwrap(), &format!("permute {perm:?} grad"));
    }
}

#[test]
fn sums_softmax_and_their_grads() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(4);
    // d больше и меньше 256 потоков группы; много строк
    for (rows, d) in [(3, 7), (5, 300), (700, 64), (1, 5000)] {
        let xs = random(rows * d, &mut rng, -4.0, 4.0);
        let x = Tensor::param(xs.clone(), &[rows, d]);
        let s = x.sum_last();
        let sm = x.softmax();
        let (gs, gsm) = (random(rows, &mut rng, -1.0, 1.0), random(rows * d, &mut rng, -1.0, 1.0));
        let loss = &(&s * &Tensor::from_vec(gs.clone(), &[rows, 1])).sum() + &(&sm * &Tensor::from_vec(gsm.clone(), &[rows, d])).sum();
        loss.backward();

        let gx = gpu.upload(&xs);
        let (out_s, out_sm, dx) = (gpu.alloc(rows), gpu.alloc(rows * d), gpu.alloc(rows * d));
        let (ggs, ggsm) = (gpu.upload(&gs), gpu.upload(&gsm));
        let mut b = gpu.batch();
        b.sum_rows(&gx, rows, d, &out_s);
        b.softmax(&gx, rows, d, &out_sm);
        b.expand_rows(&ggs, rows * d, d, &dx, false);
        b.softmax_grad(&ggsm, &out_sm, rows, d, &dx, true);
        b.submit();
        let what = format!("[{rows}, {d}]");
        close(&out_s.download(), &s.to_vec(), &format!("sum_last {what}"));
        close(&out_sm.download(), &sm.to_vec(), &format!("softmax {what}"));
        close(&dx.download(), &x.grad().unwrap(), &format!("sum_last + softmax grad {what}"));
    }
}

#[test]
fn cross_entropy_with_ignored_rows() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(5);
    let (rows, v) = (50, 1000);
    let xs = random(rows * v, &mut rng, -5.0, 5.0);
    let targets: Vec<usize> =
        (0..rows).map(|r| if r % 7 == 3 { tl_tensor::IGNORE } else { rng.gen_range(v) }).collect();
    let x = Tensor::param(xs.clone(), &[rows, v]);
    let loss = x.cross_entropy(&targets).mul_scalar(1.7); // ∂/∂loss = 1.7
    loss.backward();

    let t32: Vec<u32> = targets.iter().map(|&t| if t == tl_tensor::IGNORE { IGNORE } else { t as u32 }).collect();
    let counted = t32.iter().filter(|&&t| t != IGNORE).count();
    let (gx, gt) = (gpu.upload(&xs), gpu.upload_u32(&t32));
    let (lse, per_row, total, gloss, dx) = (gpu.alloc(rows), gpu.alloc(rows), gpu.alloc(1), gpu.upload(&[1.7]), gpu.alloc(rows * v));
    let mut b = gpu.batch();
    b.cross_entropy(&gx, &gt, rows, v, &lse, &per_row);
    b.sum_rows(&per_row, 1, rows, &total);
    b.cross_entropy_grad(&gx, &gt, &lse, &gloss, rows, v, counted, &dx, false);
    b.submit();
    close(&[1.7 * total.download()[0] / counted as f32], &loss.to_vec(), "loss");
    close(&dx.download(), &x.grad().unwrap(), "cross_entropy grad");
}

#[test]
fn embedding_and_its_grad() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(6);
    let (vocab, d) = (50, 12);
    let ids: Vec<usize> = (0..300).map(|_| rng.gen_range(vocab - 5)).collect(); // последние 5 не встречаются
    let ws = random(vocab * d, &mut rng, -1.0, 1.0);
    let w = Tensor::param(ws.clone(), &[vocab, d]);
    let y = w.embedding(&ids);
    let g = random(y.numel(), &mut rng, -1.0, 1.0);
    backward_with(&y, &g);

    let (starts, rows) = embedding_index(&ids, vocab);
    let ids32: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    let (gw, gids, gs, gr, gg) =
        (gpu.upload(&ws), gpu.upload_u32(&ids32), gpu.upload_u32(&starts), gpu.upload_u32(&rows), gpu.upload(&g));
    let (out, dw) = (gpu.alloc(y.numel()), gpu.alloc(vocab * d));
    let mut b = gpu.batch();
    b.embedding(&gw, &gids, d, &out);
    b.embedding_grad(&gg, &gs, &gr, d, &dw, false);
    b.submit();
    close(&out.download(), &y.to_vec(), "embedding");
    close(&dw.download(), &w.grad().unwrap(), "embedding grad");
}

#[test]
fn adamw_matches_tl_nn_over_several_steps() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(7);
    let cfg = tl_nn::AdamWConfig { lr: 1e-2, ..Default::default() };
    // матрица (с затуханием весов) и вектор (без)
    let shapes: [&[usize]; 2] = [&[6, 5], &[5]];
    let init: Vec<Vec<f32>> = shapes.iter().map(|s| random(s.iter().product(), &mut rng, -1.0, 1.0)).collect();
    let params: Vec<Tensor> = init.iter().zip(shapes).map(|(w, s)| Tensor::param(w.clone(), s)).collect();
    let mut opt = tl_nn::AdamW::new(params.clone(), cfg.clone());
    let bufs: Vec<_> = init.iter().map(|w| (gpu.upload(w), gpu.alloc(w.len()), gpu.zeros(w.len()), gpu.zeros(w.len()))).collect();
    for t in 1..=3 {
        let grads: Vec<Vec<f32>> = init.iter().map(|w| random(w.len(), &mut rng, -1.0, 1.0)).collect();
        opt.zero_grad();
        for (p, g) in params.iter().zip(&grads) {
            backward_with(p, g);
        }
        opt.step();
        let mut b = gpu.batch();
        for (((w, gb, m, v), g), shape) in bufs.iter().zip(&grads).zip(shapes) {
            b.upload(g, gb);
            let step = AdamW { lr: cfg.lr, beta1: cfg.beta1, beta2: cfg.beta2, eps: cfg.eps, weight_decay: cfg.weight_decay, t };
            b.adamw(step, shape.len() >= 2, w, gb, m, v, 1.0);
        }
        b.submit();
        for ((w, ..), p) in bufs.iter().zip(&params) {
            close(&w.download(), &p.to_vec(), &format!("adamw step {t}"));
        }
    }
}

#[test]
fn grad_norm_sum_of_squares() {
    let Some(gpu) = gpu() else { return };
    // несколько «градиентов» — в свои ячейки одного буфера, потом одна общая сумма
    let mut rng = Rng::new(8);
    let parts: Vec<Vec<f32>> = [3000, 7, 600].iter().map(|&n| random(n, &mut rng, -1.0, 1.0)).collect();
    let (cells, total) = (gpu.alloc(parts.len()), gpu.alloc(1));
    let bufs: Vec<_> = parts.iter().map(|p| gpu.upload(p)).collect();
    let mut b = gpu.batch();
    for (i, (buf, p)) in bufs.iter().zip(&parts).enumerate() {
        b.sum_squares(buf, 1, p.len(), &cells, i);
    }
    b.sum_rows(&cells, 1, parts.len(), &total);
    b.submit();
    let each: Vec<f32> = parts.iter().map(|p| p.iter().map(|x| x * x).sum()).collect();
    close(&cells.download(), &each, "sum of squares per part");
    close(&total.download(), &[each.iter().sum()], "sum of squares");
}

#[test]
fn copy_head_ops_match_cpu() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(9);
    let (b, t, s, v) = (2, 5, 6, 300); // в строках есть повторы токенов
    let ids: Vec<usize> = (0..b * s).map(|_| rng.gen_range(4)).collect();
    let av = random(b * t * s, &mut rng, 0.0, 1.0);
    let (zv, gatev) = (random(b * t * v, &mut rng, -3.0, 3.0), random(b * t, &mut rng, -2.0, 2.0));

    // CPU: y = pointer_mix(z, gate, scatter_cols(a))
    let a = Tensor::param(av.clone(), &[b, t, s]);
    let z = Tensor::param(zv.clone(), &[b, t, v]);
    let gate = Tensor::param(gatev.clone(), &[b, t, 1]);
    let c = a.scatter_cols(&ids, v);
    let y = z.pointer_mix(&gate, &c, 1e-9);
    let gy = random(y.numel(), &mut rng, -1.0, 1.0);
    backward_with(&y, &gy);

    let idx = scatter_index(&ids, b, s);
    let ids32: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    let (pos, starts, uid, gids) =
        (gpu.upload_u32(&idx.pos), gpu.upload_u32(&idx.starts), gpu.upload_u32(&idx.uid), gpu.upload_u32(&ids32));
    let (ga, gz, gg, ggy) = (gpu.upload(&av), gpu.upload(&zv), gpu.upload(&gatev), gpu.upload(&gy));
    let (gc, out, dz, dc, dgate, da) =
        (gpu.alloc(b * t * v), gpu.alloc(b * t * v), gpu.alloc(b * t * v), gpu.alloc(b * t * v), gpu.alloc(b * t), gpu.alloc(b * t * s));
    let mut batch = gpu.batch();
    batch.scatter_cols(&ga, (&pos, &starts, &uid, idx.rows_at), b, t, s, v, &gc);
    batch.pointer_mix(&gz, &gg, &gc, b * t, v, 1e-9, &out);
    batch.pointer_mix_grad(&ggy, &gz, &gg, &gc, b * t, v, 1e-9, (&dz, &dc, &dgate), false);
    batch.scatter_cols_grad(&dc, &gids, b, t, s, v, &da, false);
    batch.submit();
    close(&gc.download(), &c.to_vec(), "scatter_cols");
    close(&out.download(), &y.to_vec(), "pointer_mix");
    close(&dz.download(), &z.grad().unwrap(), "pointer_mix dz");
    close(&dgate.download(), &gate.grad().unwrap(), "pointer_mix dgate");
    close(&da.download(), &a.grad().unwrap(), "scatter_cols grad");
}

#[test]
fn causal_softmax_and_grad() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(10);
    // t меньше и больше 256 потоков группы
    for (batch, t) in [(3, 7), (2, 300)] {
        let n = batch * t * t;
        let xs = random(n, &mut rng, -4.0, 4.0);
        let x = Tensor::param(xs.clone(), &[batch, t, t]);
        let y = x.causal_softmax(0.3);
        let g = random(n, &mut rng, -1.0, 1.0);
        backward_with(&y, &g);

        let (gx, gy, gg, dx) = (gpu.upload(&xs), gpu.alloc(n), gpu.upload(&g), gpu.alloc(n));
        let mut b = gpu.batch();
        b.causal_softmax(&gx, batch * t, t, 0.3, &gy);
        b.causal_softmax_grad(&gg, &gy, batch * t, t, 0.3, &dx, false);
        b.submit();
        close(&gy.download(), &y.to_vec(), &format!("causal_softmax t={t}"));
        close(&dx.download(), &x.grad().unwrap(), &format!("causal_softmax grad t={t}"));
    }
}

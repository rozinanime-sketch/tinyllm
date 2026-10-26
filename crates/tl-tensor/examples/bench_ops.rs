//! Время отдельных операций на размерах модели small (batch 8, seq 256, D 256, 4 головы).
//! Запуск: cargo run --release -p tl-tensor --example bench_ops

use std::time::Instant;

use tl_tensor::{Rng, Tensor};

fn bench(name: &str, inputs: &[&Tensor], f: impl Fn() -> Tensor) {
    let reps = 3;
    let (mut fwd, mut bwd) = (0.0, 0.0);
    for _ in 0..reps {
        for x in inputs {
            x.zero_grad();
        }
        let t0 = Instant::now();
        let y = f();
        let t1 = Instant::now();
        y.sum().backward();
        fwd += (t1 - t0).as_secs_f64();
        bwd += t1.elapsed().as_secs_f64();
    }
    println!("{name:<28} forward {:>7.1} ms   backward {:>7.1} ms", fwd * 1e3 / reps as f64, bwd * 1e3 / reps as f64);
}

fn main() {
    let mut rng = Rng::new(0);
    let (b, t, d, h, dh, v) = (8, 256, 256, 4, 64, 4096);
    let x = Tensor::randn(&[b, t, d], 1.0, &mut rng).into_param();
    let w = Tensor::randn(&[d, d], 0.02, &mut rng).into_param();
    let g = Tensor::ones(&[d]).into_param();
    let q = Tensor::randn(&[b, h, t, dh], 1.0, &mut rng).into_param();
    let scores = Tensor::randn(&[b, h, t, t], 1.0, &mut rng).into_param();
    let mask = Tensor::zeros(&[t, t]);
    let cos = Tensor::randn(&[t, dh], 1.0, &mut rng);
    let logits = Tensor::randn(&[b * t, v], 1.0, &mut rng).into_param();
    let emb = Tensor::randn(&[v, d], 0.02, &mut rng).into_param();
    let targets: Vec<usize> = (0..b * t).map(|_| rng.gen_range(v)).collect();
    let ids: Vec<usize> = (0..b * t).map(|_| rng.gen_range(v)).collect();

    println!("threads: {}", tl_tensor::num_threads());

    // «чистый» gemm без тензоров: сколько GFLOP/s даёт само ядро
    for &(m, k, n) in &[(256, 256, 4096), (2048, 256, 4096), (256, 2048, 4096)] {
        let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let bm: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
        let mut out = vec![0.0f32; m * n];
        let t0 = Instant::now();
        tl_tensor::gemm(&a, false, &bm, false, &mut out, m, k, n);
        let s = t0.elapsed().as_secs_f64();
        println!("raw gemm {m}x{k}x{n:<14} {:>7.1} ms   {:.1} GFLOP/s", s * 1e3, 2.0 * (m * k * n) as f64 / s / 1e9);
    }
    bench("matmul x·W [B,T,D]x[D,D]", &[&x, &w], || x.matmul(&w));
    bench("matmul logits x·Eᵀ", &[&x, &emb], || x.matmul(&emb.transpose()));
    bench("q·kᵀ [B,H,T,Dh]", &[&q], || q.matmul(&q.transpose()));
    bench("scores + mask (broadcast)", &[&scores], || &scores + &mask);
    bench("softmax [B,H,T,T]", &[&scores], || scores.softmax());
    bench("permute heads", &[&x], || x.reshape(&[b, t, h, dh]).permute(&[0, 2, 1, 3]));
    bench("q * cos (broadcast)", &[&q], || &q * &cos);
    bench("rmsnorm", &[&x, &g], || {
        let inv = (&x * &x).mean_last().add_scalar(1e-5).powf(-0.5);
        &(&x * &inv) * &g
    });
    bench("x + x (residual)", &[&x], || &x + &x);
    bench("silu", &[&x], || x.silu());
    bench("cross_entropy [B·T,V]", &[&logits], || logits.cross_entropy(&targets));
    bench("embedding", &[&emb], || emb.embedding(&ids));
}

//! Одно умножение заданного размера — для профилировщика (`perf stat`).
//!
//! Запуск: cargo run --release -p tl-tensor --example gemm_prof -- 2048 2048 2048 10
//! Размеры и число повторов по умолчанию: 2048 2048 2048 10.

use std::time::Instant;

use tl_tensor::gemm;

fn arg(args: &[String], i: usize, default: usize) -> usize {
    args.get(i).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (m, k, n) = (arg(&args, 0, 2048), arg(&args, 1, 2048), arg(&args, 2, 2048));
    let reps = arg(&args, 3, 10);

    let a = vec![0.5f32; m * k];
    let b = vec![0.25f32; k * n];
    let mut out = vec![0.0f32; m * n];

    gemm(&a, false, &b, false, &mut out, m, k, n); // прогрев
    let started = Instant::now();
    for _ in 0..reps {
        gemm(&a, false, &b, false, &mut out, m, k, n);
    }
    let secs = started.elapsed().as_secs_f64();
    let flops = 2.0 * m as f64 * k as f64 * n as f64 * reps as f64;
    println!(
        "threads={} {m}x{k}x{n} x{reps}: {:.2} GFLOPS, {:.1} ms/умножение, checksum {:.1}",
        tl_tensor::num_threads(),
        flops / secs / 1e9,
        secs / reps as f64 * 1e3,
        out[0]
    );
}

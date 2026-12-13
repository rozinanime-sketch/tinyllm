//! Сравнение обычного gemm и алгоритма Штрассена.
//!
//! Запуск: cargo run --release -p tl-tensor --example bench_strassen

use std::time::Instant;

use tl_tensor::{gemm, gemm_strassen};

fn pseudo(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn main() {
    println!("threads={}", tl_tensor::num_threads());
    for (m, k, n) in [(512usize, 512usize, 512usize), (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096)] {
        let mut seed = 11u64;
        let a: Vec<f32> = (0..m * k).map(|_| pseudo(&mut seed)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| pseudo(&mut seed)).collect();

        let mut reference = vec![0.0f32; m * n];
        gemm(&a, false, &b, false, &mut reference, m, k, n);

        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let reps = if m >= 4096 { 2 } else if m >= 2048 { 3 } else { 5 };

        println!("\n{m}x{k}x{n}:");
        for depth in [0usize, 1, 2, 3] {
            let mut out = vec![0.0f32; m * n];
            let run = |out: &mut Vec<f32>| {
                if depth == 0 {
                    gemm(&a, false, &b, false, out, m, k, n);
                } else {
                    gemm_strassen(&a, &b, out, m, k, n, depth);
                }
            };
            run(&mut out); // прогрев
            let started = Instant::now();
            for _ in 0..reps {
                out.fill(0.0);
                run(&mut out);
            }
            let secs = started.elapsed().as_secs_f64();

            let worst = reference
                .iter()
                .zip(&out)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let label = if depth == 0 { "gemm".to_string() } else { format!("штрассен d={depth}") };
            println!(
                "  {label:<16} {:8.1} GFLOPS   {:.1} мс   расхождение {:.2e}",
                flops * reps as f64 / secs / 1e9,
                secs / reps as f64 * 1e3,
                worst
            );
        }
    }
}

//! Умножение с арифметикой fp16 против fp32 на формах шага medium (4 × 512 = 2048 токенов):
//! скорость и ошибка относительно fp32.
//! Запуск: cargo run --release -p tl-gpu --example bench_f16

use tl_gpu::{Gpu, Tile};
use tl_tensor::Rng;

fn main() {
    let gpu = Gpu::new().expect("no GPU");
    assert!(gpu.has_fp16(), "{} has no fp16 arithmetic", gpu.name());
    println!("GPU: {}", gpu.name());
    let t = 2048;
    // (что это, batch, m, k, n, a_trans, b_trans, масштаб чисел)
    let shapes = [
        ("q/k/v/o проекция", 1, t, 512, 512, false, true, 1.0),
        ("FFN вверх", 1, t, 512, 1376, false, true, 1.0),
        ("FFN вниз", 1, t, 1376, 512, false, true, 1.0),
        ("логиты", 1, t, 512, 4096, false, true, 1.0),
        ("град. входа FFN", 1, t, 1376, 512, false, false, 1e-3),
        ("град. весов FFN", 1, 512, t, 1376, true, false, 1e-3),
        ("внимание Q·Kᵀ", 32, 512, 64, 512, false, true, 1.0),
    ];
    let mut rng = Rng::new(0);
    // прогрев: частота видеокарты поднимается не сразу
    let w = gpu.alloc(t * 4096);
    for _ in 0..30 {
        let mut b = gpu.batch();
        for _ in 0..10 {
            b.gemm(&w, false, &w, true, &w, 512, 512, 512, false);
        }
        b.submit();
    }
    // TL_BENCH_SECONDS=N — N секунд подряд одно умножение (FFN вниз), скорость каждую секунду:
    // видно, держит ли видеокарта темп под долгой нагрузкой
    if let Some(secs) = std::env::var("TL_BENCH_SECONDS").ok().and_then(|s| s.parse::<u64>().ok()) {
        let (m, k, n) = (t, 1376, 512);
        let a = gpu.upload(&(0..m * k).map(|_| rng.next_f32()).collect::<Vec<_>>());
        let b = gpu.upload(&(0..k * n).map(|_| rng.next_f32()).collect::<Vec<_>>());
        let c = gpu.alloc(m * n);
        // TL_BENCH_DELAY=N — подождать N секунд без нагрузки: провал от начала нагрузки
        // или от запуска программы
        if let Some(d) = std::env::var("TL_BENCH_DELAY").ok().and_then(|s| s.parse::<u64>().ok()) {
            std::thread::sleep(std::time::Duration::from_secs(d));
        }
        // TL_BENCH_REPS — умножений в одном пакете (по умолчанию 20)
        let reps: usize = std::env::var("TL_BENCH_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs() < secs {
            let (mut busy, mut flops, s0) = (0.0, 0.0, std::time::Instant::now());
            while s0.elapsed().as_secs_f64() < 1.0 {
                let mut rec = gpu.batch();
                for _ in 0..reps {
                    rec.gemm_tiled(&a, false, &b, true, &c, 1, m, k, n, false, Tile::T128V4);
                }
                busy += rec.submit();
                flops += reps as f64 * 2.0 * (m * k * n) as f64;
            }
            println!("{:>3}s  {:>6.0} GF/s (по часам видеокарты)", t0.elapsed().as_secs(), flops / busy / 1e9);
        }
        return;
    }
    println!("{:<20} {:>10} {:>10} {:>7} {:>12}", "", "fp32 GF/s", "fp16 GF/s", "×", "отн. ошибка");
    for (name, batch, m, k, n, at, bt, scale) in shapes {
        let a: Vec<f32> = (0..batch * m * k).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect();
        let b: Vec<f32> = (0..batch * k * n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
        let (c32, c16) = (gpu.alloc(batch * m * n), gpu.alloc(batch * m * n));
        let flops = 2.0 * (batch * m * k * n) as f64;
        let run = |tile: Tile, c: &tl_gpu::Buffer| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut rec = gpu.batch();
                for _ in 0..10 {
                    rec.gemm_tiled(&ga, at, &gb, bt, c, batch, m, k, n, false, tile);
                }
                best = best.min(rec.submit() / 10.0);
            }
            flops / best / 1e9
        };
        let (f32s, f16s) = (run(Tile::T128V4, &c32), run(Tile::T128H, &c16));
        let (x, y) = (c32.download(), c16.download());
        let err = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        let size = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        println!("{name:<20} {f32s:>10.0} {f16s:>10.0} {:>7.2} {:>12.1e}", f16s / f32s, err / size);
    }
}

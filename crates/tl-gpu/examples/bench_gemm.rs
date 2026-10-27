//! Скорость умножения матриц: видеокарта против CPU-шного tl_tensor::gemm
//! на размерах шага обучения модели small (batch 4 × ctx 512 = 2048 токенов).
//! Запуск: cargo run --release -p tl-gpu --example bench_gemm

use std::time::Instant;

use tl_gpu::Gpu;
use tl_tensor::Rng;

fn main() {
    let gpu = Gpu::new().expect("no GPU");
    println!("GPU: {}, CPU threads: {}\n", gpu.name(), tl_tensor::num_threads());
    let mut rng = Rng::new(0);
    let t = 2048;
    // (что это, batch, m, k, n, a_trans, b_trans)
    let shapes = [
        ("q,k,v проекции", 1, t, 256, 768, false, true),
        ("FFN вверх", 1, t, 256, 704, false, true),
        ("FFN вниз", 1, t, 704, 256, false, true),
        ("логиты", 1, t, 256, 4096, false, true),
        ("град. весов логитов", 1, 4096, t, 256, true, false),
        ("внимание Q·Kᵀ", 16, 512, 64, 512, false, true),
    ];
    println!("{:<22} {:>9} {:>9} {:>9} {:>9} {:>7}", "", "CPU мс", "GPU мс", "CPU GF/s", "GPU GF/s", "×");
    for (name, batch, m, k, n, at, bt) in shapes {
        let a: Vec<f32> = (0..batch * m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..batch * k * n).map(|_| rng.next_f32()).collect();
        let mut c = vec![0.0; batch * m * n];
        let flops = 2.0 * (batch * m * k * n) as f64;

        let mut cpu = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            for i in 0..batch {
                let (a, b) = (&a[i * m * k..][..m * k], &b[i * k * n..][..k * n]);
                tl_tensor::gemm(a, at, b, bt, &mut c[i * m * n..][..m * n], m, k, n);
            }
            cpu = cpu.min(t0.elapsed().as_secs_f64());
        }

        let (ga, gb, gc) = (gpu.upload(&a), gpu.upload(&b), gpu.alloc(batch * m * n));
        let reps = 20;
        let mut gpu_t = f64::MAX;
        for _ in 0..3 {
            let mut rec = gpu.batch();
            for _ in 0..reps {
                rec.gemm_batched(&ga, at, &gb, bt, &gc, batch, m, k, n, false);
            }
            gpu_t = gpu_t.min(rec.submit() / reps as f64);
        }
        println!(
            "{name:<22} {:>9.2} {:>9.2} {:>9.0} {:>9.0} {:>7.1}",
            cpu * 1e3,
            gpu_t * 1e3,
            flops / cpu * 1e-9,
            flops / gpu_t * 1e-9,
            cpu / gpu_t
        );
    }

    // копирование туда-обратно — цена, если данные не живут в видеопамяти постоянно
    let data = vec![1.0f32; t * 4096];
    let t0 = Instant::now();
    let buf = gpu.upload(&data);
    let up = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let _ = buf.download();
    let down = t0.elapsed().as_secs_f64();
    let mb = (data.len() * 4) as f64 / 1e6;
    println!("\nкопирование {mb:.0} МБ: в видеопамять {:.1} мс, обратно {:.1} мс", up * 1e3, down * 1e3);
}

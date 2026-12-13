//! GFLOPS нашего gemm на нескольких размерах — для сверки с BLAS/numpy.
//!
//! Запуск: cargo run --release -p tl-tensor --example bench_gemm_gflops
//! Сверка: python3 scripts/bench_gemm_vs_blas.py

use std::time::Instant;

use tl_tensor::gemm;

fn main() {
    // Формы из жизни: голова внимания, линейный слой модели small, крупный слой.
    let shapes: [(usize, usize, usize); 5] = [
        (128, 256, 128),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
    ];

    println!("threads={}", tl_tensor::num_threads());
    let mut checksum = 0.0f32;
    for (m, k, n) in shapes {
        let a = vec![0.5f32; m * k];
        let b = vec![0.25f32; k * n];
        let mut out = vec![0.0f32; m * n];

        // Прогрев: первый вызов платит за ленивую инициализацию пула потоков.
        gemm(&a, false, &b, false, &mut out, m, k, n);

        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        // Крутим фиксированное время, а не фиксированное число повторов:
        // иначе на малых формах замер ловит таймер, а на больших — планировщик.
        let mut best = 0.0f64;
        let mut reps = 0usize;
        for _ in 0..3 {
            let started = Instant::now();
            let mut count = 0usize;
            while started.elapsed().as_secs_f64() < 0.3 {
                gemm(&a, false, &b, false, &mut out, m, k, n);
                count += 1;
            }
            let secs = started.elapsed().as_secs_f64();
            best = best.max(flops * count as f64 / secs / 1e9);
            reps = count;
        }
        checksum += out[0];
        println!("{m}x{k}x{n}\t{best:.3}\t{reps}");
    }
    // Контрольная сумма: пусть компилятор не выбросит вычисления.
    println!("checksum\t{:.1}", checksum);
}

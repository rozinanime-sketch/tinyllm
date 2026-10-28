//! Каждое ядро сверяется с CPU-версией из tl-tensor.
//! Без видеокарты (нет Vulkan-устройства) тесты пропускаются с сообщением.

use tl_gpu::{Gpu, Tile};
use tl_tensor::Rng;

fn gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            // TL_GPU_REQUIRE=1 (проверка на облачной машине): нет GPU — ошибка, а не пропуск
            assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
            eprintln!("skipping: {e}");
            None
        }
    }
}

fn random(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn adds_two_arrays() {
    let Some(gpu) = gpu() else { return };
    let n = 1000; // не кратно 256: проверяем хвост
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 0.5 * i as f32).collect();
    let (ga, gb, gc) = (gpu.upload(&a), gpu.upload(&b), gpu.alloc(n));
    let mut batch = gpu.batch();
    batch.add(&ga, &gb, &gc);
    batch.submit();
    let want: Vec<f32> = (0..n).map(|i| 1.5 * i as f32).collect();
    assert_eq!(gc.download(), want);
}

#[test]
fn gemm_matches_cpu_in_all_layouts() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(7);
    // размеры не кратны плитке 64×64×16 — проверяем края
    for &(m, k, n) in &[(1, 1, 1), (5, 3, 7), (64, 16, 64), (70, 33, 100), (130, 257, 65), (200, 40, 300), (132, 36, 260), (4, 4, 4)] {
        for a_trans in [false, true] {
            for b_trans in [false, true] {
                for accumulate in [false, true] {
                    let a = random(m * k, &mut rng);
                    let b = random(k * n, &mut rng);
                    let c0 = random(m * n, &mut rng);
                    let mut want = if accumulate { c0.clone() } else { vec![0.0; m * n] };
                    tl_tensor::gemm(&a, a_trans, &b, b_trans, &mut want, m, k, n);

                    let v4 = m.is_multiple_of(4) && k.is_multiple_of(4) && n.is_multiple_of(4);
                    let tiles: &[Tile] = if v4 { &[Tile::T64, Tile::T128, Tile::T128V4] } else { &[Tile::T64, Tile::T128] };
                    for &tile in tiles {
                        let (ga, gb, gc) = (gpu.upload(&a), gpu.upload(&b), gpu.upload(&c0));
                        let mut batch = gpu.batch();
                        batch.gemm_tiled(&ga, a_trans, &gb, b_trans, &gc, 1, m, k, n, accumulate, tile);
                        batch.submit();
                        let d = max_diff(&gc.download(), &want);
                        let what = format!("{tile:?} {m}×{k}×{n} at={a_trans} bt={b_trans} acc={accumulate}");
                        assert!(d < 1e-4 * (k as f32).sqrt(), "{what}: diff {d}");
                    }
                }
            }
        }
    }
}

#[test]
fn batched_gemm_and_chained_dispatches() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(8);
    let (batch, m, k, n) = (3, 20, 30, 40);
    let a = random(batch * m * k, &mut rng);
    let b = random(batch * k * n, &mut rng);
    let mut want = vec![0.0; batch * m * n];
    for i in 0..batch {
        tl_tensor::gemm(&a[i * m * k..][..m * k], false, &b[i * k * n..][..k * n], false, &mut want[i * m * n..][..m * n], m, k, n);
    }
    // второй запуск в том же пакете читает результат первого: c2 = c + c
    let (ga, gb, gc, gc2) = (gpu.upload(&a), gpu.upload(&b), gpu.alloc(batch * m * n), gpu.alloc(batch * m * n));
    let mut rec = gpu.batch();
    rec.gemm_batched(&ga, false, &gb, false, &gc, batch, m, k, n, false);
    rec.add(&gc, &gc, &gc2);
    rec.submit();
    assert!(max_diff(&gc.download(), &want) < 1e-4);
    let doubled: Vec<f32> = want.iter().map(|x| 2.0 * x).collect();
    assert!(max_diff(&gc2.download(), &doubled) < 2e-4);
}

/// Градиент весов aᵀ·b с длинным k идёт через split-K: куски k считаются отдельно и складываются.
#[test]
fn split_k_weight_gradients_match_cpu() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng::new(11);
    for &(m, k, n) in &[(256, 4096, 256), (256, 4096, 704), (512, 2048, 512), (100, 3000, 60)] {
        for accumulate in [false, true] {
            let a = random(k * m, &mut rng);
            let b = random(k * n, &mut rng);
            let c0 = random(m * n, &mut rng);
            let mut want = if accumulate { c0.clone() } else { vec![0.0; m * n] };
            tl_tensor::gemm(&a, true, &b, false, &mut want, m, k, n);
            let (ga, gb, gc) = (gpu.upload(&a), gpu.upload(&b), gpu.upload(&c0));
            let mut batch = gpu.batch();
            batch.gemm(&ga, true, &gb, false, &gc, m, k, n, accumulate);
            batch.submit();
            let d = max_diff(&gc.download(), &want);
            assert!(d < 1e-4 * (k as f32).sqrt(), "{m}×{k}×{n} acc={accumulate}: diff {d}");
        }
    }
}

/// Умножение с арифметикой fp16: та же раскладка, ошибка — как у fp16 (~1e-3 от размера чисел).
#[test]
fn fp16_gemm_matches_cpu_within_half_precision() {
    let Some(gpu) = gpu() else { return };
    if !gpu.has_fp16() {
        eprintln!("skipping: no fp16 arithmetic");
        return;
    }
    let mut rng = Rng::new(13);
    // узкие: n ≤ 64 и m ≤ 64 — свои плитки 128×64 и 64×128
    for &(m, k, n) in &[(256, 512, 256), (132, 36, 260), (4, 4, 4), (300, 1024, 128), (512, 512, 64), (64, 512, 512), (200, 300, 40)] {
        for a_trans in [false, true] {
            for b_trans in [false, true] {
                for accumulate in [false, true] {
                    let a = random(m * k, &mut rng);
                    let b = random(k * n, &mut rng);
                    let c0 = random(m * n, &mut rng);
                    let mut want = if accumulate { c0.clone() } else { vec![0.0; m * n] };
                    tl_tensor::gemm(&a, a_trans, &b, b_trans, &mut want, m, k, n);
                    let (ga, gb, gc) = (gpu.upload(&a), gpu.upload(&b), gpu.upload(&c0));
                    let mut batch = gpu.batch();
                    batch.gemm_tiled(&ga, a_trans, &gb, b_trans, &gc, 1, m, k, n, accumulate, Tile::T128H);
                    batch.submit();
                    let d = max_diff(&gc.download(), &want);
                    let size = want.iter().fold(0.0f32, |s, x| s.max(x.abs()));
                    assert!(d < 4e-3 * size.max(1.0), "{m}×{k}×{n} at={a_trans} bt={b_trans} acc={accumulate}: diff {d} of {size}");
                }
            }
        }
    }
}

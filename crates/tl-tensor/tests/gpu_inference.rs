//! Операции для генерации на видеокарте считают то же, что на процессоре.
//! Без видеокарты тесты пропускаются.

use tl_tensor::{no_grad, Rng, Tensor};

fn rand(shape: &[usize], rng: &mut Rng) -> Vec<f32> {
    (0..shape.iter().product::<usize>()).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
}

fn pair(shape: &[usize], rng: &mut Rng) -> (Tensor, Tensor) {
    let data = rand(shape, rng);
    let gpu = Tensor::from_vec(data.clone(), shape);
    gpu.to_gpu();
    (Tensor::from_vec(data, shape), gpu)
}

#[track_caller]
fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()), "[{i}]: gpu {g}, cpu {w}");
    }
}

fn gpu_ok() -> bool {
    match tl_tensor::gpu::available() {
        Ok(_) => true,
        Err(e) => {
            eprintln!("skipping: {e}");
            false
        }
    }
}

#[test]
fn matmul_t_matches_matmul_of_transpose() {
    if !gpu_ok() {
        return;
    }
    let mut rng = Rng::new(1);
    // общая вторая матрица (веса словаря) и пачка матриц (кэш ключей)
    for (sa, sb) in [(vec![5, 7], vec![9, 7]), (vec![2, 3, 1, 8], vec![2, 3, 11, 8]), (vec![4, 1, 6], vec![4, 13, 6])] {
        let (a, ga) = pair(&sa, &mut rng);
        let (b, gb) = pair(&sb, &mut rng);
        let want = a.matmul(&b.transpose());
        let got = no_grad(|| ga.matmul_t(&gb));
        assert_eq!(got.shape(), want.shape());
        close(&got.to_vec(), &want.to_vec());
    }
}

#[test]
fn write_rows_matches_cpu() {
    if !gpu_ok() {
        return;
    }
    let mut rng = Rng::new(2);
    let (cpu, gpu) = pair(&[3, 2, 10, 4], &mut rng);
    let (src, gsrc) = pair(&[2, 2, 3, 4], &mut rng);
    cpu.write_rows(&src, &[2, 0], &[7, 1]);
    gpu.write_rows(&gsrc, &[2, 0], &[7, 1]);
    close(&gpu.to_vec(), &cpu.to_vec());
    // запись видна следующим операциям на видеокарте
    close(&no_grad(|| gpu.mul_scalar(2.0)).to_vec(), &cpu.mul_scalar(2.0).to_vec());
}

#[test]
fn attn_decode_matches_cpu_and_masked_softmax() {
    if !gpu_ok() {
        return;
    }
    let mut rng = Rng::new(3);
    let (b, h, t, d) = (3, 2, 300, 16);
    let (q, gq) = pair(&[b, h, 1, d], &mut rng);
    let (k, gk) = pair(&[b, h, t, d], &mut rng);
    let (v, gv) = pair(&[b, h, t, d], &mut rng);
    let pos = [0, 299, 120];
    let cpu = q.attn_decode(&k, &v, &pos, 0.25);
    close(&no_grad(|| gq.attn_decode(&gk, &gv, &pos, 0.25)).to_vec(), &cpu.to_vec());
    // то же, что маска -inf за позицией и обычный softmax
    let mask: Vec<f32> =
        pos.iter().flat_map(|&p| (0..h).flat_map(move |_| (0..t).map(move |j| if j <= p { 0.0 } else { f32::NEG_INFINITY }))).collect();
    let scores = &q.matmul(&k.transpose()).mul_scalar(0.25) + &Tensor::from_vec(mask, &[b, h, 1, t]);
    close(&cpu.to_vec(), &scores.softmax().matmul(&v).to_vec());
}

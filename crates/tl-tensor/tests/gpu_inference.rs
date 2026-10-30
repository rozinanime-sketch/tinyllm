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
            // TL_GPU_REQUIRE=1 (проверка на облачной машине): нет GPU — ошибка, а не пропуск
            assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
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

#[test]
fn attn_decode_gqa_matches_cpu_and_expanded_softmax() {
    if !gpu_ok() {
        return;
    }
    let mut rng = Rng::new(4);
    // GQA: 6 голов запросов, 2 головы KV (3 группы)
    let (b, h_q, h_kv, t, d) = (2, 6, 2, 200, 16);
    let (q, gq) = pair(&[b, h_q, 1, d], &mut rng);
    let (k, gk) = pair(&[b, h_kv, t, d], &mut rng);
    let (v, gv) = pair(&[b, h_kv, t, d], &mut rng);
    let pos = [50, 180];
    let cpu = q.attn_decode(&k, &v, &pos, 0.25);
    close(&no_grad(|| gq.attn_decode(&gk, &gv, &pos, 0.25)).to_vec(), &cpu.to_vec());

    // Проверяем, что совпадает с явным повторением голов
    let k_rep = k.repeat_kv(h_q / h_kv);
    let v_rep = v.repeat_kv(h_q / h_kv);
    let mask: Vec<f32> =
        pos.iter().flat_map(|&p| (0..h_q).flat_map(move |_| (0..t).map(move |j| if j <= p { 0.0 } else { f32::NEG_INFINITY }))).collect();
    let scores = &q.matmul(&k_rep.transpose()).mul_scalar(0.25) + &Tensor::from_vec(mask, &[b, h_q, 1, t]);
    close(&cpu.to_vec(), &scores.softmax().matmul(&v_rep).to_vec());
}

/// Слитые операции на видеокарте: значения и градиенты как на процессоре.
#[test]
fn fused_ops_match_cpu_forward_and_backward() {
    if !gpu_ok() {
        return;
    }
    let mut rng = Rng::new(7);
    // (что, формы входов, функция)
    type F = fn(&[Tensor], &[Tensor]) -> Tensor;
    let cases: [(&str, Vec<Vec<usize>>, F); 4] = [
        ("rms_norm", vec![vec![300, 64], vec![64]], |x, _| x[0].rms_norm(&x[1], 1e-5)),
        ("rope", vec![vec![2, 3, 10, 8]], |x, c| x[0].rope(&c[0], &c[1])),
        ("silu_mul", vec![vec![1000], vec![1000]], |x, _| x[0].silu_mul(&x[1])),
        ("rope_heads", vec![vec![2, 10, 3, 8]], |x, c| x[0].rope_heads(&c[0], &c[1])),
    ];
    let tables: Vec<Vec<f32>> = (0..2).map(|_| rand(&[10, 8], &mut rng)).collect();
    for (name, shapes, f) in cases {
        let data: Vec<Vec<f32>> = shapes.iter().map(|s| rand(s, &mut rng)).collect();
        let make = |gpu: bool| {
            let xs: Vec<Tensor> = data.iter().zip(&shapes).map(|(d, s)| Tensor::from_vec(d.clone(), s).into_param()).collect();
            let cs: Vec<Tensor> = tables.iter().map(|t| Tensor::from_vec(t.clone(), &[10, 8])).collect();
            if gpu {
                xs.iter().chain(&cs).for_each(Tensor::to_gpu);
            }
            (xs, cs)
        };
        let (cx, cc) = make(false);
        let (gx, gc) = make(true);
        let (cy, gy) = (f(&cx, &cc), f(&gx, &gc));
        close(&gy.to_vec(), &cy.to_vec());
        let w = rand(cy.shape(), &mut rng);
        let (wc, wg) = (Tensor::from_vec(w.clone(), cy.shape()), Tensor::from_vec(w, cy.shape()));
        wg.to_gpu();
        (&cy * &wc).sum().backward();
        (&gy * &wg).sum().backward();
        for (i, (c, g)) in cx.iter().zip(&gx).enumerate() {
            let (cg, gg) = (c.grad().unwrap(), g.grad().unwrap());
            assert!(cg.iter().zip(&gg).all(|(p, q)| (p - q).abs() <= 1e-3 * (1.0 + p.abs())), "{name}: grad of input {i}");
        }
    }
}

/// Сумма квадратов градиентов на видеокарте (длинные — частями) как на процессоре.
#[test]
fn grad_norm_of_long_gradients_matches_cpu() {
    if !gpu_ok() {
        return;
    }
    let mut rng = Rng::new(8);
    let shapes: [&[usize]; 3] = [&[512, 1376], &[7, 13], &[100_003]];
    let (mut want, mut gpu) = (0.0f64, Vec::new());
    for s in shapes {
        let data = rand(s, &mut rng);
        // градиент Σx² — это 2x
        want += data.iter().map(|&v| (2.0 * v as f64).powi(2)).sum::<f64>();
        let g = Tensor::from_vec(data, s).into_param();
        g.to_gpu();
        (&g * &g).sum().backward();
        gpu.push(g);
    }
    let got = Tensor::grad_sq_sum_all(&gpu);
    assert!((got - want).abs() <= 1e-4 * want, "gpu {got}, cpu {want}");
}

#[test]
fn flash_attn_causal_matches_cpu_and_standard_attention() {
    let mut rng = Rng::new(42);
    // GQA: 4 query heads, 2 KV heads (2 группы), seq_len 16, head_dim 8
    let (b, h_q, h_kv, t, d) = (2, 4, 2, 16, 8);
    let q = Tensor::randn(&[b, h_q, t, d], 1.0, &mut rng);
    let k = Tensor::randn(&[b, h_kv, t, d], 1.0, &mut rng);
    let v = Tensor::randn(&[b, h_kv, t, d], 1.0, &mut rng);
    let scale = 1.0 / (d as f32).sqrt();

    let flash_cpu = q.flash_attn_causal(&k, &v, scale);

    // Эталонное вычисление через явный repeat_kv, causal_softmax и matmul
    let k_rep = k.repeat_kv(h_q / h_kv);
    let v_rep = v.repeat_kv(h_q / h_kv);
    let ref_out = q.matmul(&k_rep.transpose()).causal_softmax(scale).matmul(&v_rep);

    close(&flash_cpu.to_vec(), &ref_out.to_vec());

    if gpu_ok() {
        let (gq, gk, gv) = (q.clone(), k.clone(), v.clone());
        gq.to_gpu();
        gk.to_gpu();
        gv.to_gpu();
        let flash_gpu = no_grad(|| gq.flash_attn_causal(&gk, &gv, scale));
        close(&flash_gpu.to_vec(), &flash_cpu.to_vec());
    }
}

#[test]
fn flash_attn_causal_backward_matches_standard_attention() {
    let mut rng = Rng::new(42);
    // GQA: 4 query heads, 2 KV heads (2 группы), seq_len 8, head_dim 8
    let (b, h_q, h_kv, t, d) = (2, 4, 2, 8, 8);
    let q_init = Tensor::randn(&[b, h_q, t, d], 0.5, &mut rng);
    let k_init = Tensor::randn(&[b, h_kv, t, d], 0.5, &mut rng);
    let v_init = Tensor::randn(&[b, h_kv, t, d], 0.5, &mut rng);
    let grad_target = Tensor::randn(&[b, h_q, t, d], 0.5, &mut rng);
    let scale = 1.0 / (d as f32).sqrt();

    // 1. Эталонный градиент через стандартное внимание с autograd
    let q_ref = q_init.clone().into_param();
    let k_ref = k_init.clone().into_param();
    let v_ref = v_init.clone().into_param();
    let k_rep = k_ref.repeat_kv(h_q / h_kv);
    let v_rep = v_ref.repeat_kv(h_q / h_kv);
    let ref_out = q_ref.matmul(&k_rep.transpose()).causal_softmax(scale).matmul(&v_rep);
    let ref_loss = (&ref_out * &grad_target).sum();
    ref_loss.backward();

    let ref_dq = q_ref.grad().unwrap();
    let ref_dk = k_ref.grad().unwrap();
    let ref_dv = v_ref.grad().unwrap();

    // 2. CPU FlashAttention backward
    let q_flash = q_init.clone().into_param();
    let k_flash = k_init.clone().into_param();
    let v_flash = v_init.clone().into_param();
    let flash_out = q_flash.flash_attn_causal(&k_flash, &v_flash, scale);
    let flash_loss = (&flash_out * &grad_target).sum();
    flash_loss.backward();

    close(&q_flash.grad().unwrap(), &ref_dq);
    close(&k_flash.grad().unwrap(), &ref_dk);
    close(&v_flash.grad().unwrap(), &ref_dv);

    // 3. GPU FlashAttention backward (если доступен GPU)
    if gpu_ok() {
        let gq = q_init.clone().into_param();
        let gk = k_init.clone().into_param();
        let gv = v_init.clone().into_param();
        let gt = grad_target.clone();
        gq.to_gpu();
        gk.to_gpu();
        gv.to_gpu();
        gt.to_gpu();

        let gpu_out = gq.flash_attn_causal(&gk, &gv, scale);
        let gpu_loss = (&gpu_out * &gt).sum();
        gpu_loss.backward();

        close(&gq.grad().unwrap(), &ref_dq);
        close(&gk.grad().unwrap(), &ref_dk);
        close(&gv.grad().unwrap(), &ref_dv);
    }
}

//! Проверка градиентов: сравниваем аналитический градиент автограда
//! с численным (центральные разности) для каждой операции.

use tl_tensor::{Rng, Tensor};

/// `f` строит скалярный лосс из входов. Чтобы градиенты не были тривиальными
/// (например, у softmax сумма выходов всегда 1), лосс умножается на случайные веса.
fn check(name: &str, shapes: &[&[usize]], positive: bool, f: impl Fn(&[Tensor]) -> Tensor) {
    let mut rng = Rng::new(42);
    let inputs: Vec<Tensor> = shapes
        .iter()
        .map(|s| {
            let t = if positive {
                Tensor::uniform(s, 0.5, 2.0, &mut rng)
            } else {
                Tensor::randn(s, 1.0, &mut rng)
            };
            t.into_param()
        })
        .collect();

    // случайные веса под форму выхода
    let probe = f(&inputs);
    let weights = Tensor::randn(probe.shape(), 1.0, &mut rng);
    let loss_fn = |xs: &[Tensor]| (&f(xs) * &weights).sum();

    let loss = loss_fn(&inputs);
    loss.backward();

    let eps = 1e-2f32;
    for (ti, t) in inputs.iter().enumerate() {
        let analytic = t.grad().unwrap_or_else(|| panic!("{name}: no grad for input {ti}"));
        let base = t.to_vec();
        for i in 0..base.len() {
            let mut plus = base.clone();
            plus[i] += eps;
            t.set_data(plus);
            let lp = loss_fn(&inputs).item();
            let mut minus = base.clone();
            minus[i] -= eps;
            t.set_data(minus);
            let lm = loss_fn(&inputs).item();
            t.set_data(base.clone());

            let numeric = (lp - lm) / (2.0 * eps);
            let tol = 2e-2 * (1.0 + numeric.abs());
            assert!(
                (analytic[i] - numeric).abs() <= tol,
                "{name}: input {ti} elem {i}: analytic {} vs numeric {}",
                analytic[i],
                numeric
            );
        }
    }
}

#[test]
fn add_sub_mul_div_same_shape() {
    check("add", &[&[2, 3], &[2, 3]], false, |x| &x[0] + &x[1]);
    check("sub", &[&[2, 3], &[2, 3]], false, |x| &x[0] - &x[1]);
    check("mul", &[&[2, 3], &[2, 3]], false, |x| &x[0] * &x[1]);
    check("div", &[&[2, 3], &[2, 3]], true, |x| &x[0] / &x[1]);
}

#[test]
fn broadcasting() {
    check("add bias", &[&[4, 3], &[3]], false, |x| &x[0] + &x[1]);
    check("mul col", &[&[4, 3], &[4, 1]], false, |x| &x[0] * &x[1]);
    check("sub 3d", &[&[2, 3, 4], &[3, 1]], false, |x| &x[0] - &x[1]);
    check("div both", &[&[3, 1], &[1, 4]], true, |x| &x[0] / &x[1]);
}

#[test]
fn same_tensor_twice() {
    // x * x: градиент должен накопиться из обоих входов (2x)
    check("square", &[&[5]], false, |x| &x[0] * &x[0]);
}

#[test]
fn unary_ops() {
    check("neg", &[&[6]], false, |x| -&x[0]);
    check("mul_scalar", &[&[6]], false, |x| x[0].mul_scalar(1.7));
    check("add_scalar", &[&[6]], false, |x| x[0].add_scalar(-0.4));
    check("powf", &[&[6]], true, |x| x[0].powf(-0.5));
    check("sqrt", &[&[6]], true, |x| x[0].sqrt());
    check("exp", &[&[6]], false, |x| x[0].exp());
    check("log", &[&[6]], true, |x| x[0].log());
    check("tanh", &[&[6]], false, |x| x[0].tanh());
    check("gelu", &[&[8]], false, |x| x[0].gelu());
    check("silu", &[&[8]], false, |x| x[0].silu());
    // сдвиг в положительную область, чтобы не попадать в излом relu
    check("relu", &[&[8]], true, |x| x[0].add_scalar(-1.0).relu());
}

#[test]
fn matmul_variants() {
    check("matmul 2d", &[&[3, 4], &[4, 5]], false, |x| x[0].matmul(&x[1]));
    check("matmul 3d x 2d", &[&[2, 3, 4], &[4, 5]], false, |x| x[0].matmul(&x[1]));
    check("matmul batched", &[&[2, 3, 4], &[2, 4, 5]], false, |x| x[0].matmul(&x[1]));
    check("matmul 4d batched", &[&[2, 2, 3, 4], &[2, 2, 4, 3]], false, |x| x[0].matmul(&x[1]));
}

#[test]
fn shape_ops() {
    check("transpose 2d", &[&[3, 4]], false, |x| x[0].transpose());
    check("transpose 3d", &[&[2, 3, 4]], false, |x| x[0].transpose());
    check("reshape", &[&[2, 6]], false, |x| x[0].reshape(&[3, 4]));
    check("attn scores", &[&[2, 3, 4], &[2, 3, 4]], false, |x| x[0].matmul(&x[1].transpose()));
    check("permute heads", &[&[2, 3, 4, 2]], false, |x| x[0].permute(&[0, 2, 1, 3]));
    check("permute cycle", &[&[2, 3, 4]], false, |x| x[0].permute(&[2, 0, 1]));
}

#[test]
fn permute_values() {
    // [2, 3] -> [3, 2] — то же, что транспонирование
    let a = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], &[2, 3]);
    assert_eq!(a.permute(&[1, 0]).to_vec(), a.transpose().to_vec());
    // [B=1, T=2, H=2, D=2] -> [B, H, T, D]: головы становятся снаружи
    let x = Tensor::from_vec((0..8).map(|v| v as f32).collect(), &[1, 2, 2, 2]);
    let y = x.permute(&[0, 2, 1, 3]);
    assert_eq!(y.shape(), &[1, 2, 2, 2]);
    assert_eq!(y.to_vec(), vec![0., 1., 4., 5., 2., 3., 6., 7.]);
    // туда и обратно — исходный тензор
    let z = Tensor::randn(&[2, 3, 4], 1.0, &mut Rng::new(0));
    assert_eq!(z.permute(&[2, 0, 1]).permute(&[1, 2, 0]).to_vec(), z.to_vec());
}

#[test]
fn reductions() {
    check("sum", &[&[3, 4]], false, |x| x[0].sum());
    check("mean", &[&[3, 4]], false, |x| x[0].mean());
    check("sum_last", &[&[3, 4]], false, |x| x[0].sum_last());
    check("mean_last", &[&[2, 3, 4]], false, |x| x[0].mean_last());
}

#[test]
fn softmax_and_loss() {
    check("softmax", &[&[3, 5]], false, |x| x[0].softmax());
    check("softmax 3d", &[&[2, 3, 4]], false, |x| x[0].softmax());
    // взвешенная сумма, иначе Σ softmax = const и градиент всегда 0
    check("causal_softmax", &[&[2, 4, 4], &[2, 4, 4]], false, |x| x[0].causal_softmax(0.7) * &x[1]);
    check("cross_entropy", &[&[4, 6]], false, |x| x[0].cross_entropy(&[0, 5, 2, 2]));
}

#[test]
fn embedding_with_repeated_ids() {
    check("embedding", &[&[7, 3]], false, |x| x[0].embedding(&[1, 4, 1, 6, 0]));
}

#[test]
fn scatter_cols_with_repeated_ids() {
    // B=2, T=3, S=4, V=5; в первой строке токен 1 встречается дважды
    check("scatter_cols", &[&[2, 3, 4]], false, |x| x[0].scatter_cols(&[1, 3, 1, 0, 4, 2, 2, 0], 5));
}

#[test]
fn pointer_mix_gradients() {
    // copy должен быть положительным (это вероятности), поэтому берём модуль
    check("pointer_mix", &[&[2, 3, 5], &[2, 3, 1], &[2, 3, 5]], false, |x| {
        x[0].pointer_mix(&x[1], &x[2].mul(&x[2]).add_scalar(0.1), 1e-6)
    });
}

#[test]
fn pointer_mix_equals_primitives() {
    let mut rng = Rng::new(3);
    let z = Tensor::randn(&[2, 3, 5], 1.0, &mut rng);
    let s = Tensor::randn(&[2, 3, 1], 1.0, &mut rng);
    let c = Tensor::randn(&[2, 3, 5], 1.0, &mut rng).mul_scalar(0.0).add_scalar(0.2);
    let g = s.neg().exp().add_scalar(1.0).powf(-1.0);
    let want = (&(&g * &z.softmax()) + &(&g.neg().add_scalar(1.0) * &c)).add_scalar(1e-6).log().to_vec();
    let got = z.pointer_mix(&s, &c, 1e-6).to_vec();
    for (w, g) in want.iter().zip(&got) {
        assert!((w - g).abs() < 1e-5, "{w} vs {g}");
    }
}

#[test]
fn scatter_cols_equals_onehot_matmul() {
    let a = Tensor::randn(&[2, 3, 4], 1.0, &mut Rng::new(1));
    let ids = [1, 3, 1, 0, 4, 2, 2, 0];
    let mut onehot = vec![0.0; 2 * 4 * 5];
    for (p, &id) in ids.iter().enumerate() {
        onehot[p * 5 + id] = 1.0;
    }
    let want = a.matmul(&Tensor::from_vec(onehot, &[2, 4, 5])).to_vec();
    let got = a.scatter_cols(&ids, 5).to_vec();
    for (w, g) in want.iter().zip(&got) {
        assert!((w - g).abs() < 1e-6, "{w} vs {g}");
    }
}

#[test]
fn layer_norm_from_primitives() {
    // LayerNorm собирается из готовых операций: (x - mean) / sqrt(var + eps) * g + b
    check("layernorm", &[&[3, 6], &[6], &[6]], false, |x| {
        let mean = x[0].mean_last();
        let centered = &x[0] - &mean;
        let var = (&centered * &centered).mean_last();
        let inv_std = var.add_scalar(1e-5).powf(-0.5);
        &(&(&centered * &inv_std) * &x[1]) + &x[2]
    });
}

#[test]
fn values_are_correct() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]);
    assert_eq!(a.matmul(&b).to_vec(), vec![19.0, 22.0, 43.0, 50.0]);
    assert_eq!(a.transpose().to_vec(), vec![1.0, 3.0, 2.0, 4.0]);

    let s = Tensor::from_vec(vec![1.0, 1.0, 1.0, 1.0], &[2, 2]).softmax();
    assert!(s.to_vec().iter().all(|&p| (p - 0.5).abs() < 1e-6));

    // равномерные логиты по 4 классам -> loss = ln(4)
    let l = Tensor::zeros(&[3, 4]).cross_entropy(&[0, 1, 2]);
    assert!((l.item() - 4.0f32.ln()).abs() < 1e-5);
}

#[test]
fn no_grad_inputs_build_no_graph() {
    let a = Tensor::ones(&[2, 2]);
    let b = Tensor::ones(&[2, 2]);
    let c = &a + &b;
    assert!(!c.requires_grad());
}

#[test]
fn no_grad_skips_the_graph() {
    let x = Tensor::param(vec![1.0, 2.0], &[2]);
    let y = tl_tensor::no_grad(|| (&x * &x).sum());
    assert!(!y.requires_grad());
    assert_eq!(y.item(), 5.0);
    // после выхода из no_grad граф снова строится
    assert!((&x * &x).sum().requires_grad());
}

#[test]
fn cross_entropy_ignores_masked_positions() {
    use tl_tensor::IGNORE;
    check("ce masked", &[&[4, 6]], false, |x| x[0].cross_entropy(&[IGNORE, 5, IGNORE, 2]));

    // loss по маске равен loss по одним учитываемым строкам
    let logits = Tensor::randn(&[3, 5], 1.0, &mut Rng::new(7)).into_param();
    let masked = logits.cross_entropy(&[1, IGNORE, 4]).item();
    let rows = logits.to_vec();
    let only = Tensor::from_vec([&rows[..5], &rows[10..]].concat(), &[2, 5]).cross_entropy(&[1, 4]).item();
    assert!((masked - only).abs() < 1e-6);
    // у пропущенной строки градиента нет
    logits.cross_entropy(&[1, IGNORE, 4]).backward();
    assert!(logits.grad().unwrap()[5..10].iter().all(|&g| g == 0.0));
}

#[test]
fn causal_softmax_equals_scale_mask_softmax() {
    let (t, scale) = (5, 0.37);
    let mask: Vec<f32> = (0..t * t).map(|i| if i % t > i / t { f32::NEG_INFINITY } else { 0.0 }).collect();
    let x = Tensor::randn(&[2, 3, t, t], 2.0, &mut Rng::new(11));
    let fused = x.causal_softmax(scale).to_vec();
    let plain = (&x.mul_scalar(scale) + &Tensor::from_vec(mask, &[t, t])).softmax().to_vec();
    for (a, b) in fused.iter().zip(&plain) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn fused_rms_norm_rope_silu_mul() {
    check("rms_norm", &[&[3, 8], &[8]], false, |x| x[0].rms_norm(&x[1], 1e-5));
    // таблицы — хвост формы ([T, D] на [B, T, D]) и вся форма
    let mut rng = Rng::new(5);
    let (cos, sin) = (Tensor::randn(&[4, 6], 1.0, &mut rng), Tensor::randn(&[4, 6], 1.0, &mut rng));
    check("rope", &[&[2, 4, 6]], false, |x| x[0].rope(&cos, &sin));
    let (cf, sf) = (Tensor::randn(&[2, 4, 6], 1.0, &mut rng), Tensor::randn(&[2, 4, 6], 1.0, &mut rng));
    check("rope full tables", &[&[2, 4, 6]], false, |x| x[0].rope(&cf, &sf));
    check("silu_mul", &[&[3, 5], &[3, 5]], false, |x| x[0].silu_mul(&x[1]));
    let (ch, sh) = (Tensor::randn(&[3, 4], 1.0, &mut rng), Tensor::randn(&[3, 4], 1.0, &mut rng));
    check("rope_heads", &[&[2, 3, 2, 4]], false, |x| x[0].rope_heads(&ch, &sh));
}

#[test]
fn rope_heads_equals_permute_then_rope() {
    let mut rng = Rng::new(9);
    let x = Tensor::randn(&[2, 3, 2, 4], 1.0, &mut rng);
    let (c, s) = (Tensor::randn(&[3, 4], 1.0, &mut rng), Tensor::randn(&[3, 4], 1.0, &mut rng));
    let (a, b) = (x.rope_heads(&c, &s), x.permute(&[0, 2, 1, 3]).rope(&c, &s));
    assert_eq!(a.shape(), b.shape());
    assert!(a.to_vec().iter().zip(b.to_vec()).all(|(p, q)| (p - q).abs() < 1e-6));
}

#[test]
fn fused_ops_equal_their_unfused_versions() {
    let mut rng = Rng::new(6);
    let x = Tensor::randn(&[5, 8], 1.0, &mut rng);
    let w = Tensor::randn(&[8], 1.0, &mut rng);
    let unfused = &(&x * &(&x * &x).mean_last().add_scalar(1e-5).powf(-0.5)) * &w;
    let close = |a: &Tensor, b: &Tensor| a.to_vec().iter().zip(b.to_vec()).all(|(p, q)| (p - q).abs() < 1e-5);
    assert!(close(&x.rms_norm(&w, 1e-5), &unfused));
    let (a, b) = (Tensor::randn(&[4, 3], 1.0, &mut rng), Tensor::randn(&[4, 3], 1.0, &mut rng));
    assert!(close(&a.silu_mul(&b), &(&a.silu() * &b)));
}

#[test]
fn repeat_kv_forward_and_grad() {
    let mut rng = Rng::new(13);
    // [B=2, H_kv=2, T=3, D=4] повтор в 3 группы -> [2, 6, 3, 4]
    check("repeat_kv", &[&[2, 2, 3, 4]], false, |x| x[0].repeat_kv(3));

    // Проверка совпадения значений
    let x = Tensor::randn(&[2, 2, 3, 4], 1.0, &mut rng);
    let r = x.repeat_kv(2);
    assert_eq!(r.shape(), &[2, 4, 3, 4]);
    let xv = x.to_vec();
    let rv = r.to_vec();
    let block = 3 * 4;
    for bi in 0..2 {
        for hi in 0..2 {
            let src = &xv[(bi * 2 + hi) * block..(bi * 2 + hi + 1) * block];
            for gi in 0..2 {
                let dst = &rv[((bi * 2 + hi) * 2 + gi) * block..((bi * 2 + hi) * 2 + gi + 1) * block];
                assert_eq!(src, dst);
            }
        }
    }
}

#[test]
fn flash_attn_causal_gradcheck() {
    // [B=1, H_q=2, T=3, D=4] и [B=1, H_kv=1, T=3, D=4]
    check(
        "flash_attn_causal",
        &[&[1, 2, 3, 4], &[1, 1, 3, 4], &[1, 1, 3, 4]],
        false,
        |x| x[0].flash_attn_causal(&x[1], &x[2], 0.5),
    );
}

#[test]
fn slice_rows_gradcheck() {
    // [N=6, D=5], срез со 2 строки длины 3
    check(
        "slice_rows",
        &[&[6, 5]],
        false,
        |x| x[0].slice_rows(2, 3),
    );
}

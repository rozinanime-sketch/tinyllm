//! Проверки слоёв (градиенты против численных) и оптимизатора.

use tl_nn::{
    clip_grad_norm, cosine_lr, AdamW, AdamWConfig, Embedding, LayerNorm, Linear, Module, RMSNorm,
    Rope, SwiGLU,
};
use tl_tensor::{Rng, Tensor};

/// Сравнивает градиенты параметров с центральными разностями.
/// `loss_fn` должна строить скалярный лосс из текущих значений параметров.
fn gradcheck(name: &str, params: &[Tensor], loss_fn: impl Fn() -> Tensor) {
    for p in params {
        p.zero_grad();
    }
    loss_fn().backward();

    let eps = 1e-2f32;
    for (pi, p) in params.iter().enumerate() {
        let analytic = p.grad().unwrap_or_else(|| panic!("{name}: no grad for param {pi}"));
        let base = p.to_vec();
        for i in 0..base.len() {
            let mut plus = base.clone();
            plus[i] += eps;
            p.set_data(plus);
            let lp = loss_fn().item();
            let mut minus = base.clone();
            minus[i] -= eps;
            p.set_data(minus);
            let lm = loss_fn().item();
            p.set_data(base.clone());

            let numeric = (lp - lm) / (2.0 * eps);
            let tol = 2e-2 * (1.0 + numeric.abs());
            assert!(
                (analytic[i] - numeric).abs() <= tol,
                "{name}: param {pi} elem {i}: analytic {} vs numeric {}",
                analytic[i],
                numeric
            );
        }
    }
}

/// Взвешенная сумма выхода случайными весами, чтобы градиенты не были тривиальными.
fn probe_loss(y: &Tensor, rng_seed: u64) -> Tensor {
    let mut rng = Rng::new(rng_seed);
    let w = Tensor::randn(y.shape(), 1.0, &mut rng);
    (y * &w).sum()
}

#[test]
fn linear_gradients() {
    let mut rng = Rng::new(1);
    // крупные веса: при std 0.02 численные разности тонут в погрешности f32
    let layer = Linear::with_init(4, 3, true, 0.5, &mut rng);
    let x = Tensor::randn(&[2, 5, 4], 1.0, &mut rng).into_param();
    let mut ps = layer.parameters();
    ps.push(x.clone());
    gradcheck("linear", &ps, || probe_loss(&layer.forward(&x), 7));
}

#[test]
fn linear_without_bias() {
    let mut rng = Rng::new(2);
    let layer = Linear::with_init(3, 2, false, 0.5, &mut rng);
    assert_eq!(layer.parameters().len(), 1);
    let x = Tensor::randn(&[4, 3], 1.0, &mut rng);
    gradcheck("linear no bias", &layer.parameters(), || probe_loss(&layer.forward(&x), 7));
}

#[test]
fn layer_norm_gradients_and_values() {
    let mut rng = Rng::new(3);
    let ln = LayerNorm::new(6);
    // небольшие возмущения gamma/beta, чтобы проверка не шла только вокруг 1 и 0
    ln.gamma.set_data(Tensor::uniform(&[6], 0.5, 1.5, &mut rng).to_vec());
    ln.beta.set_data(Tensor::randn(&[6], 0.3, &mut rng).to_vec());
    let x = Tensor::randn(&[3, 6], 1.0, &mut rng).into_param();
    let mut ps = ln.parameters();
    ps.push(x.clone());
    gradcheck("layernorm", &ps, || probe_loss(&ln.forward(&x), 7));

    // с gamma = 1, beta = 0 каждая строка выхода имеет среднее 0 и дисперсию ≈ 1
    let ln = LayerNorm::new(8);
    let y = ln.forward(&Tensor::randn(&[4, 8], 3.0, &mut rng)).to_vec();
    for row in y.chunks(8) {
        let mean: f32 = row.iter().sum::<f32>() / 8.0;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 8.0;
        assert!(mean.abs() < 1e-5, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-3, "var {var}");
    }
}

#[test]
fn embedding_gradients() {
    let mut rng = Rng::new(4);
    let emb = Embedding::new(10, 4, &mut rng);
    let ids = [3, 7, 3, 0, 9];
    let y = emb.forward(&ids);
    assert_eq!(y.shape(), &[5, 4]);
    gradcheck("embedding", &emb.parameters(), || probe_loss(&emb.forward(&ids), 7));
}

#[test]
fn mlp_block_gradients() {
    // кусок будущего трансформера: LN -> Linear -> GELU -> Linear + residual
    let mut rng = Rng::new(5);
    let ln = LayerNorm::new(4);
    let fc = Linear::with_init(4, 8, true, 0.5, &mut rng);
    let proj = Linear::with_init(8, 4, true, 0.5, &mut rng);
    let x = Tensor::randn(&[2, 3, 4], 1.0, &mut rng).into_param();
    let mut ps = vec![x.clone()];
    ps.extend(ln.parameters());
    ps.extend(fc.parameters());
    ps.extend(proj.parameters());
    gradcheck("mlp block", &ps, || {
        let h = proj.forward(&fc.forward(&ln.forward(&x)).gelu());
        probe_loss(&(&x + &h), 7)
    });
}

#[test]
fn num_params_counts_everything() {
    let mut rng = Rng::new(6);
    assert_eq!(Linear::new(10, 20, &mut rng).num_params(), 10 * 20 + 20);
    assert_eq!(LayerNorm::new(16).num_params(), 32);
    assert_eq!(Embedding::new(100, 8, &mut rng).num_params(), 800);
}

#[test]
fn adamw_first_step_is_exact() {
    // На первом шаге m̂ = g и v̂ = g², поэтому шаг ≈ lr · sign(g).
    // Затухание: только у 2D-параметра, смещение не затухает.
    let w = Tensor::param(vec![1.0, -2.0], &[1, 2]);
    let b = Tensor::param(vec![0.5], &[1]);
    let cfg = AdamWConfig { lr: 0.1, weight_decay: 0.1, ..AdamWConfig::default() };
    let mut opt = AdamW::new(vec![w.clone(), b.clone()], cfg);

    let c = Tensor::from_vec(vec![3.0, -0.5], &[1, 2]);
    let loss = &(&w * &c).sum() + &b.mul_scalar(-4.0).sum();
    opt.zero_grad();
    loss.backward();
    opt.step();

    let wv = w.to_vec();
    assert!((wv[0] - (1.0 - 0.1 * (1.0 + 0.1 * 1.0))).abs() < 1e-5, "{wv:?}");
    assert!((wv[1] - (-2.0 - 0.1 * (-1.0 + 0.1 * -2.0))).abs() < 1e-5, "{wv:?}");
    assert!((b.item() - (0.5 + 0.1)).abs() < 1e-5, "{}", b.item());
    assert_eq!(opt.step_count(), 1);
}

#[test]
fn adamw_fits_linear_regression() {
    // учим y = x · W* + b* по точкам; loss должен уйти почти в ноль
    let mut rng = Rng::new(7);
    let w_true = Tensor::randn(&[3, 2], 1.0, &mut rng);
    let b_true = Tensor::from_vec(vec![0.5, -1.0], &[2]);
    let x = Tensor::randn(&[64, 3], 1.0, &mut rng);
    let y = &x.matmul(&w_true) + &b_true;

    let layer = Linear::new(3, 2, &mut rng);
    let cfg = AdamWConfig { lr: 0.05, weight_decay: 0.0, ..AdamWConfig::default() };
    let mut opt = AdamW::new(layer.parameters(), cfg);
    let mut loss_val = f32::MAX;
    for _ in 0..500 {
        let diff = &layer.forward(&x) - &y;
        let loss = (&diff * &diff).mean();
        opt.zero_grad();
        loss.backward();
        opt.step();
        loss_val = loss.item();
    }
    assert!(loss_val < 1e-4, "loss {loss_val}");
}

#[test]
fn clip_grad_norm_scales_down_only_when_needed() {
    let p = Tensor::param(vec![0.0, 0.0], &[2]);
    let c = Tensor::from_vec(vec![3.0, 4.0], &[2]);

    (&p * &c).sum().backward(); // градиент [3, 4], норма 5
    let norm = clip_grad_norm(std::slice::from_ref(&p), 1.0);
    assert!((norm - 5.0).abs() < 1e-5);
    let g = p.grad().unwrap();
    assert!((g[0] - 0.6).abs() < 1e-4 && (g[1] - 0.8).abs() < 1e-4, "{g:?}");

    p.zero_grad();
    (&p * &c).sum().backward();
    clip_grad_norm(std::slice::from_ref(&p), 10.0);
    assert_eq!(p.grad().unwrap(), vec![3.0, 4.0]);
}

#[test]
fn cosine_schedule_shape() {
    let (warm, total, max, min) = (10, 110, 1e-3, 1e-4);
    assert!((cosine_lr(0, warm, total, max, min) - 1e-4).abs() < 1e-9);
    assert!((cosine_lr(9, warm, total, max, min) - max).abs() < 1e-9);
    assert!((cosine_lr(60, warm, total, max, min) - (min + max) / 2.0).abs() < 1e-6);
    assert!((cosine_lr(110, warm, total, max, min) - min).abs() < 1e-9);
    // после разогрева lr только убывает
    let lrs: Vec<f32> = (warm..total).map(|s| cosine_lr(s, warm, total, max, min)).collect();
    assert!(lrs.windows(2).all(|w| w[0] >= w[1]));
}

#[test]
fn rms_norm_gradients_and_values() {
    let mut rng = Rng::new(10);
    let norm = RMSNorm::new(6, 1e-5);
    norm.gamma.set_data(Tensor::uniform(&[6], 0.5, 1.5, &mut rng).to_vec());
    let x = Tensor::randn(&[2, 3, 6], 1.0, &mut rng).into_param();
    let mut ps = norm.parameters();
    ps.push(x.clone());
    gradcheck("rmsnorm", &ps, || probe_loss(&norm.forward(&x), 7));

    // с gamma = 1 среднее квадратов каждой строки ≈ 1
    let y = RMSNorm::new(8, 1e-6).forward(&Tensor::randn(&[4, 8], 5.0, &mut rng)).to_vec();
    for row in y.chunks(8) {
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / 8.0;
        assert!((ms - 1.0).abs() < 1e-3, "mean square {ms}");
    }
}

#[test]
fn swiglu_gradients() {
    let mut rng = Rng::new(11);
    let mlp = SwiGLU::new(4, 6, 0.5, &mut rng);
    for p in mlp.parameters() {
        // крупнее стандартных 0.02, чтобы численные разности были осмысленными
        p.set_data(Tensor::randn(p.shape(), 0.5, &mut rng).to_vec());
    }
    assert_eq!(mlp.num_params(), 3 * 4 * 6);
    let x = Tensor::randn(&[2, 3, 4], 1.0, &mut rng).into_param();
    let mut ps = mlp.parameters();
    ps.push(x.clone());
    gradcheck("swiglu", &ps, || probe_loss(&mlp.forward(&x), 7));
}

#[test]
fn rope_rotates_and_keeps_length() {
    let rope = Rope::new(4, 10000.0);
    // позиция 0: угол 0, вектор не меняется
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
    assert_eq!(rope.apply(&x, 0).to_vec(), x.to_vec());

    // поворот не меняет длину вектора
    let mut rng = Rng::new(12);
    let x = Tensor::randn(&[5, 4], 1.0, &mut rng);
    let y = rope.apply(&x, 3);
    for (a, b) in x.to_vec().chunks(4).zip(y.to_vec().chunks(4)) {
        let na: f32 = a.iter().map(|v| v * v).sum();
        let nb: f32 = b.iter().map(|v| v * v).sum();
        assert!((na - nb).abs() < 1e-4, "{na} vs {nb}");
    }
}

#[test]
fn rope_score_depends_only_on_distance() {
    // q·k для пары позиций (m, n) должно совпадать с (m + s, n + s)
    let rope = Rope::new(8, 10000.0);
    let mut rng = Rng::new(13);
    let q = Tensor::randn(&[1, 8], 1.0, &mut rng);
    let k = Tensor::randn(&[1, 8], 1.0, &mut rng);
    let score = |m: usize, n: usize| {
        let (qm, kn) = (rope.apply(&q, m).to_vec(), rope.apply(&k, n).to_vec());
        qm.iter().zip(&kn).map(|(a, b)| a * b).sum::<f32>()
    };
    for (m, n) in [(5, 2), (0, 7), (10, 10)] {
        let base = score(m, n);
        for s in [1, 4, 20] {
            assert!((score(m + s, n + s) - base).abs() < 1e-3, "shift {s} at ({m},{n})");
        }
    }
}

#[test]
fn rope_gradients() {
    let rope = Rope::new(4, 10000.0);
    let x = Tensor::randn(&[2, 3, 4], 1.0, &mut Rng::new(14)).into_param();
    gradcheck("rope", std::slice::from_ref(&x), || probe_loss(&rope.apply(&x, 2), 7));
}

#[test]
fn rope_linear_scaling_scales_angles() {
    let rope_orig = Rope::new(8, 10000.0);
    let rope_scaled = Rope::with_scaling(8, 10000.0, tl_nn::RopeScaling::linear(2.0));

    let (c1, s1) = rope_orig.tables(10, 1);
    let (c2, s2) = rope_scaled.tables(20, 1);

    for (a, b) in c1.to_vec().iter().zip(c2.to_vec().iter()) {
        assert!((a - b).abs() < 1e-5, "cos mismatch: {a} vs {b}");
    }
    for (a, b) in s1.to_vec().iter().zip(s2.to_vec().iter()) {
        assert!((a - b).abs() < 1e-5, "sin mismatch: {a} vs {b}");
    }
}

#[test]
fn rope_yarn_scaling_blends_frequencies() {
    let factor = 4.0;
    let orig_len = 256;
    let yarn = tl_nn::RopeScaling::yarn(factor, orig_len);
    let rope = Rope::with_scaling(16, 10000.0, yarn);

    // j = 0: самая высокая частота (freq = 1.0) -> r = 256 * 1.0 / (2pi) ~ 40.74 > beta_fast(32) -> gamma = 1.0 -> freq не меняется
    let (eff_freq0, mscale0) = rope.freq_and_mscale(0);
    assert_eq!(eff_freq0, 1.0);
    assert!((mscale0 - (0.1 * factor.ln() + 1.0)).abs() < 1e-5);

    // j = 7: самая низкая частота -> freq = 10000^(-2*7/16) = 10000^(-0.875) ~ 0.000316 -> r ~ 0.0129 < beta_slow(1.0) -> gamma = 0.0 -> freq делится на factor
    let (eff_freq7, _) = rope.freq_and_mscale(7);
    let orig_freq7 = 10000.0f32.powf(-2.0 * 7.0 / 16.0);
    assert!((eff_freq7 - orig_freq7 / factor).abs() < 1e-6);
}

#[test]
fn rope_apply_to_slice_matches_apply() {
    let rope = Rope::with_scaling(8, 10000.0, tl_nn::RopeScaling::yarn(2.0, 128));
    let mut rng = Rng::new(55);
    let x = Tensor::randn(&[1, 8], 1.0, &mut rng);
    let rotated_tensor = rope.apply(&x, 15);

    let mut slice = x.to_vec();
    rope.apply_to_slice(&mut slice, 15, 1);

    for (a, b) in rotated_tensor.to_vec().iter().zip(&slice) {
        assert!((a - b).abs() < 1e-5, "slice mismatch: {a} vs {b}");
    }
}

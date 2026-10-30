use tl_model::{Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::{Rng, Tensor};
use tl_train::{log_odds, orpo_forward, orpo_loss, TokenizedPreference};

#[test]
fn log_odds_symmetry_and_monotonicity() {
    // Loss = ln(2) => p = 0.5 => odds = 1.0 => log_odds = 0.0
    let ce_half = Tensor::from_vec(vec![2.0f32.ln()], &[1]);
    let lo_half = log_odds(&ce_half).item();
    assert!(lo_half.abs() < 1e-4, "expected ~0.0 at p=0.5, got {lo_half}");

    // Более низкий loss => более высокая вероятность => более высокий log_odds
    let ce_low = Tensor::from_vec(vec![0.1], &[1]);
    let ce_high = Tensor::from_vec(vec![2.5], &[1]);
    let lo_low = log_odds(&ce_low).item();
    let lo_high = log_odds(&ce_high).item();
    assert!(lo_low > lo_high, "lower loss must give higher log odds");
}

#[test]
fn orpo_loss_penalizes_preferred_rejected() {
    let ce_w_good = Tensor::from_vec(vec![0.2], &[1]);
    let ce_l_bad = Tensor::from_vec(vec![2.0], &[1]);
    let (_, _, or_good) = orpo_loss(&ce_w_good, &ce_l_bad, 0.1);

    // Модель предпочитает rejected: ce_w = 2.0, ce_l = 0.2
    let ce_w_bad = Tensor::from_vec(vec![2.0], &[1]);
    let ce_l_good = Tensor::from_vec(vec![0.2], &[1]);
    let (_, _, or_bad) = orpo_loss(&ce_w_bad, &ce_l_good, 0.1);

    assert!(or_bad > or_good, "or_loss must be higher when model prefers rejected ({or_bad} vs {or_good})");
}

#[test]
fn orpo_training_aligns_model_preference() {
    let cfg = Config {
        vocab_size: 16,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 16,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut Rng::new(42));
    let mut opt = AdamW::new(
        model.parameters(),
        AdamWConfig {
            lr: 0.05,
            weight_decay: 0.0,
            ..AdamWConfig::default()
        },
    );

    // Промпт: [1, 2], Chosen: [3, 4], Rejected: [5, 6]
    // full_w: [1, 2, 3, 4], targets_w: [IGNORE, IGNORE, 3, 4]
    // full_l: [1, 2, 5, 6], targets_l: [IGNORE, IGNORE, 5, 6]
    let item = TokenizedPreference {
        chosen_ids: vec![1, 2, 3],
        chosen_targets: vec![tl_tensor::IGNORE, 3, 4],
        rejected_ids: vec![1, 2, 5],
        rejected_targets: vec![tl_tensor::IGNORE, 5, 6],
    };

    let (init_loss, init_sft, init_or) = orpo_forward(&model, &item, 0.2);
    let init_loss_val = init_loss.item();

    // 25 шагов оптимизации ORPO
    for _ in 0..25 {
        opt.zero_grad();
        let (loss, _, _) = orpo_forward(&model, &item, 0.2);
        loss.backward();
        opt.step();
    }

    let (final_loss, final_sft, final_or) = orpo_forward(&model, &item, 0.2);
    let final_loss_val = final_loss.item();

    println!("Initial ORPO loss: {init_loss_val:.4} (SFT: {init_sft:.4}, OR: {init_or:.4})");
    println!("Final ORPO loss:   {final_loss_val:.4} (SFT: {final_sft:.4}, OR: {final_or:.4})");

    assert!(final_loss_val < init_loss_val, "ORPO loss must decrease: {final_loss_val} vs {init_loss_val}");
    assert!(final_sft < init_sft, "SFT loss on chosen must decrease: {final_sft} vs {init_sft}");
    assert!(final_or < init_or, "Odds Ratio loss must decrease: {final_or} vs {init_or}");
}

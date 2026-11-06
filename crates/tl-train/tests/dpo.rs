use tl_model::{Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::{Rng, Tensor};
use tl_tokenizer::{Tokenizer, DEFAULT_SPECIALS};
use tl_train::{dpo_forward, dpo_loss, DpoConfig, PreferenceExample, TokenizedPreference};

fn test_cfg() -> Config {
    Config {
        vocab_size: 256 + DEFAULT_SPECIALS.len() + 10,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 96,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    }
}

#[test]
fn test_dpo_loss_penalizes_rejected_and_rewards_chosen() {
    let cfg = DpoConfig {
        beta: 0.1,
        label_smoothing: 0.0,
        length_normalization: false,
    };

    // Случай 1: Политика предпочитает chosen с асимметричными значениями reference
    let pi_w1 = Tensor::from_vec(vec![-1.0], &[1]).into_param();
    let pi_l1 = Tensor::from_vec(vec![-5.0], &[1]).into_param();
    let out1 = dpo_loss(&pi_w1, &pi_l1, -2.0, -4.0, &cfg);

    // Случай 2: Политика ошибочно предпочитает rejected (logp_w < logp_l)
    let pi_w2 = Tensor::from_vec(vec![-5.0], &[1]).into_param();
    let pi_l2 = Tensor::from_vec(vec![-1.0], &[1]).into_param();
    let out2 = dpo_loss(&pi_w2, &pi_l2, -2.0, -4.0, &cfg);

    assert!(out1.loss.item() < out2.loss.item(), "correct preference must yield lower loss");
    // Проверяем точное математическое значение потерь без сглаживания:
    // diff = 2.0, margin = 0.2
    let capped = 30.0f32 * (0.2f32 / 30.0).tanh();
    let expected_loss = (-capped).exp().ln_1p();
    assert!((out1.loss.item() - expected_loss).abs() < 1e-5);

    // chosen_reward = 0.1 * (-1.0 - (-2.0)) = 0.1
    assert!((out1.chosen_reward - 0.1).abs() < 1e-5);
    // rejected_reward = 0.1 * (-5.0 - (-4.0)) = -0.1
    assert!((out1.rejected_reward - (-0.1)).abs() < 1e-5);
    // margin = 0.1 - (-0.1) = 0.2
    assert!((out1.margin - 0.2).abs() < 1e-5);
    assert!(out1.margin > 0.0, "chosen reward must exceed rejected reward");
    assert!(out2.margin < 0.0, "wrong preference must yield negative margin");
    assert_eq!(out1.accuracy, 1.0);
    assert_eq!(out2.accuracy, 0.0);

    // Случай нейтральной границы (margin == 0.0): точность 0.0
    let pi_neutral = Tensor::from_vec(vec![-2.0], &[1]).into_param();
    let out_neutral = dpo_loss(&pi_neutral, &pi_neutral, -2.0, -2.0, &cfg);
    assert_eq!(out_neutral.margin, 0.0);
    assert_eq!(out_neutral.accuracy, 0.0);
}

#[test]
fn test_sequence_log_prob_and_masking() {
    let mut rng = Rng::new(1234);
    let model = Model::new(test_cfg(), &mut rng);
    let ids = vec![1, 2, 3, 4];
    let targets = vec![tl_tensor::IGNORE, 2, 3, 4]; // 3 активных токена

    // Проверяем суммарный логарифм вероятностей (length_normalized = false)
    let (t_sum, s_sum) = tl_train::sequence_log_prob(&model, &ids, &targets, false);
    assert_eq!(t_sum.item(), s_sum);
    assert!(s_sum < 0.0, "log probabilities must be negative");

    // Проверяем нормализованный по длине (length_normalized = true)
    let (t_norm, s_norm) = tl_train::sequence_log_prob(&model, &ids, &targets, true);
    assert_eq!(t_norm.item(), s_norm);
    assert!((s_sum - 3.0 * s_norm).abs() < 1e-4, "sum must equal 3 * average");

    // Проверяем ref_sequence_log_prob
    let s_ref = tl_train::ref_sequence_log_prob(&model, &ids, &targets, false);
    assert_eq!(s_ref, s_sum);
}

#[test]
fn test_dpo_label_smoothing() {
    let cfg_smooth = DpoConfig {
        beta: 0.1,
        label_smoothing: 0.1,
        length_normalization: false,
    };
    let cfg_raw = DpoConfig {
        beta: 0.1,
        label_smoothing: 0.0,
        length_normalization: false,
    };

    let pi_w = Tensor::from_vec(vec![-0.1], &[1]).into_param();
    let pi_l = Tensor::from_vec(vec![-10.0], &[1]).into_param();

    let out_smooth = dpo_loss(&pi_w, &pi_l, -2.0, -4.0, &cfg_smooth);
    let out_raw = dpo_loss(&pi_w, &pi_l, -2.0, -4.0, &cfg_raw);

    // Сглаживание меток предотвращает переуверенность и дает чуть больший регуляризационный штраф
    assert!(out_smooth.loss.item() > out_raw.loss.item());
    let margin: f32 = 0.1 * ((-0.1f32 - (-2.0)) - (-10.0 - (-4.0))); // 0.1 * (1.9 - (-6.0)) = 0.79
    let capped = 30.0f32 * (margin / 30.0).tanh();
    let main_l = (-capped).exp().ln_1p();
    let alt_l = capped.exp().ln_1p();
    let expected_smooth = 0.9 * main_l + 0.1 * alt_l;
    assert!((out_smooth.loss.item() - expected_smooth).abs() < 1e-5);
}

#[test]
fn test_dpo_training_aligns_preference() {
    let text = "What is the capital of Rhodes Island? The landship. The ocean.";
    let tok = Tokenizer::train(text, test_cfg().vocab_size, DEFAULT_SPECIALS, false);

    let pref = PreferenceExample {
        prompt: "What is the capital of Rhodes Island?".to_string(),
        chosen: "The landship.".to_string(),
        rejected: "The ocean.".to_string(),
    };
    let item = TokenizedPreference::from_example(&pref, &tok, 96).unwrap();

    let mut rng = Rng::new(42);
    let policy = Model::new(test_cfg(), &mut rng);
    let reference = Model::new(test_cfg(), &mut rng);

    let cfg = DpoConfig {
        beta: 0.2,
        label_smoothing: 0.0,
        length_normalization: false,
    };

    let mut opt = AdamW::new(
        policy.parameters(),
        AdamWConfig {
            lr: 0.01,
            ..AdamWConfig::default()
        },
    );

    let initial_out = dpo_forward(&policy, &reference, &item, &cfg);

    // Обучаем 10 шагов DPO
    for _ in 0..10 {
        let out = dpo_forward(&policy, &reference, &item, &cfg);
        opt.zero_grad();
        out.loss.backward();
        opt.step();
    }

    let final_out = dpo_forward(&policy, &reference, &item, &cfg);

    assert!(
        final_out.loss.item() < initial_out.loss.item(),
        "loss must decrease: {} -> {}",
        initial_out.loss.item(),
        final_out.loss.item()
    );
    assert!(
        final_out.margin > initial_out.margin,
        "reward margin must increase: {} -> {}",
        initial_out.margin,
        final_out.margin
    );
}

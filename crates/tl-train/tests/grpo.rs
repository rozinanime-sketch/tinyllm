use tl_model::{Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::Rng;
use tl_train::{
    accuracy_reward, compute_group_advantages, extract_answer, format_reward, grpo_completion_loss,
    GrpoConfig, GrpoRollout,
};

#[test]
fn test_grpo_advantages_normalization() {
    let rewards = [1.0, 2.0, 3.0, 4.0];
    let adv = compute_group_advantages(&rewards, 1e-4);
    assert_eq!(adv.len(), 4);

    // Сумма преимуществ должна быть близка к нулю (центрирование)
    let sum: f32 = adv.iter().sum();
    assert!(sum.abs() < 1e-5, "advantages must sum to 0, got {sum}");

    // Монотонность: более высокая награда -> более высокое преимущество
    assert!(adv[0] < adv[1]);
    assert!(adv[1] < adv[2]);
    assert!(adv[2] < adv[3]);

    // Лучший кандидат строго положителен, худший строго отрицателен
    assert!(adv[3] > 0.0);
    assert!(adv[0] < 0.0);

    // Одинаковые награды дают нулевое преимущество (нейтрально)
    let flat_rewards = [2.5, 2.5, 2.5];
    let flat_adv = compute_group_advantages(&flat_rewards, 1e-4);
    assert_eq!(flat_adv, vec![0.0, 0.0, 0.0]);
}

#[test]
fn test_grpo_format_and_accuracy_rewards() {
    let perfect = "<think>Let me compute 2+2. It equals 4.</think> 4";
    assert_eq!(format_reward(perfect), 1.0);
    assert_eq!(extract_answer(perfect), "4");
    assert_eq!(accuracy_reward(perfect, "4"), 1.0);
    assert_eq!(accuracy_reward(perfect, "5"), 0.0);

    let no_answer = "<think>Thinking only without answer.</think>";
    assert_eq!(format_reward(no_answer), 0.5);

    let no_tags = "Just raw text without tags";
    assert_eq!(format_reward(no_tags), 0.0);
    assert_eq!(extract_answer(no_tags), "Just raw text without tags");
    assert_eq!(accuracy_reward(no_tags, "without"), 0.8);
}

#[test]
fn test_grpo_loss_updates_model_towards_high_advantage() {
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

    let grpo_cfg = GrpoConfig {
        group_size: 2,
        clip_eps: 0.2,
        kl_coeff: 0.0,
        temperature: 0.8,
        max_new_tokens: 4,
    };

    let prompt_tokens = vec![1, 2];
    let good_completion = vec![3, 4];
    let mut full_tokens = prompt_tokens.clone();
    full_tokens.extend_from_slice(&good_completion);

    let rollout_good = GrpoRollout {
        token_ids: full_tokens.clone(),
        prompt_len: prompt_tokens.len(),
        completion_text: "good".to_string(),
        old_log_probs: vec![-1.0, -1.0],
        reward: 3.0,
        advantage: 1.5, // Положительное преимущество
    };

    // Проверяем начальный лосс
    let logits = model.forward(&full_tokens[..full_tokens.len() - 1], 1);
    let v = model.cfg.vocab_size;
    let seq_len = full_tokens.len() - 1;
    let logits_2d = logits.reshape(&[seq_len, v]);

    let (loss_init, _) = grpo_completion_loss(&logits_2d, &rollout_good, &grpo_cfg, None);
    let loss_init_val = loss_init.item();

    // Делаем несколько шагов оптимизации
    for _ in 0..5 {
        opt.zero_grad();
        let logits = model.forward(&full_tokens[..full_tokens.len() - 1], 1);
        let logits_2d = logits.reshape(&[seq_len, v]);
        let (loss, _) = grpo_completion_loss(&logits_2d, &rollout_good, &grpo_cfg, None);
        loss.backward();
        opt.step();
    }

    // Лосс модели по положительному ответу должен снизиться (вероятность вырасти)
    let logits_after = model.forward(&full_tokens[..full_tokens.len() - 1], 1);
    let logits_2d_after = logits_after.reshape(&[seq_len, v]);
    let (loss_final, _) = grpo_completion_loss(&logits_2d_after, &rollout_good, &grpo_cfg, None);

    assert!(
        loss_final.item() < loss_init_val,
        "GRPO optimization must decrease policy loss on positive advantage (init: {loss_init_val}, final: {})",
        loss_final.item()
    );
}

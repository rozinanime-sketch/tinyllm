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

    // Строгая проверка границ слов и чисел (исключение ложных подстрок, в т.ч. кириллица)
    assert_eq!(accuracy_reward("scatter caterpillar", "cat"), 0.0);
    assert_eq!(accuracy_reward("the cat sat on the mat", "cat"), 0.8);
    assert_eq!(accuracy_reward("value is 400", "4"), 0.0);
    assert_eq!(accuracy_reward("value is 4.", "4"), 0.8);
    assert_eq!(accuracy_reward("Paris.", "paris"), 1.0);
    assert_eq!(accuracy_reward("белая кошка", "шка"), 0.0);
    assert_eq!(accuracy_reward("серая кошка бежит", "кошка"), 0.8);
    assert_eq!(accuracy_reward("ответ: Лучезарный.", "лучезарный"), 0.8);
    assert_eq!(accuracy_reward("Лучезарный.", "лучезарный"), 1.0);
}

#[test]
fn test_grpo_loss_updates_model_towards_high_advantage() {
    let cfg = Config {
        vocab_size: 257,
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

#[test]
fn test_grpo_empty_prompt_and_completion_safety() {
    let cfg = Config {
        vocab_size: 257,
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
    let grpo_cfg = GrpoConfig::default();

    // 1. prompt_len == 0 guard
    let rollout_empty_prompt = GrpoRollout {
        token_ids: vec![1, 2, 3],
        prompt_len: 0,
        completion_text: "".to_string(),
        old_log_probs: vec![-1.0, -1.0, -1.0],
        reward: 1.0,
        advantage: 1.0,
    };
    let dummy_logits = tl_tensor::Tensor::zeros(&[3, 16]);
    let (loss1, surr1) = grpo_completion_loss(&dummy_logits, &rollout_empty_prompt, &grpo_cfg, None);
    assert_eq!(loss1.item(), 0.0);
    assert_eq!(surr1, 0.0);

    // 2. completion_len == 0 guard
    let rollout_empty_completion = GrpoRollout {
        token_ids: vec![1, 2],
        prompt_len: 2,
        completion_text: "".to_string(),
        old_log_probs: vec![],
        reward: 1.0,
        advantage: 1.0,
    };
    let (loss2, surr2) = grpo_completion_loss(&dummy_logits, &rollout_empty_completion, &grpo_cfg, None);
    assert_eq!(loss2.item(), 0.0);
    assert_eq!(surr2, 0.0);

    // 3. generate_group_rollouts with empty prompt string
    let tok = tl_tokenizer::Tokenizer::from_merges(vec![], &["<|endoftext|>"]);
    let mut rng = Rng::new(123);
    let rollouts = tl_train::generate_group_rollouts(&model, &tok, "", None, &grpo_cfg, &mut rng);
    assert_eq!(rollouts.len(), grpo_cfg.group_size);
    for r in rollouts {
        assert!(r.prompt_len >= 1, "prompt_len must be at least 1 even for empty prompt");
        assert!(!r.token_ids.is_empty());
    }
}

#[test]
fn test_grpo_ppo_clipping_zeroes_gradient() {
    let grpo_cfg = GrpoConfig {
        group_size: 1,
        clip_eps: 0.2,
        kl_coeff: 0.0,
        temperature: 1.0,
        max_new_tokens: 1,
    };

    // Создаем логиты для 1 токена с 4 классами
    let logits = tl_tensor::Tensor::param(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);

    // Класс 3 — выбранный токен
    // Вычисляем текущую log_prob для класса 3
    let max_l = 4.0f32;
    let sum_e = (-3.0f32).exp() + (-2.0f32).exp() + (-1.0f32).exp() + 0.0f32.exp();
    let curr_log_prob = 4.0 - max_l - sum_e.ln();

    // Случай 1: unclipped (old_log_prob == curr_log_prob, ratio = 1.0)
    let rollout_unclipped = GrpoRollout {
        token_ids: vec![1, 3], // prompt = [1], completion = [3]
        prompt_len: 1,
        completion_text: "3".to_string(),
        old_log_probs: vec![curr_log_prob],
        reward: 1.0,
        advantage: 2.0,
    };
    let (loss_unclipped, surr_unclipped) = grpo_completion_loss(&logits, &rollout_unclipped, &grpo_cfg, None);
    assert!((surr_unclipped - 2.0).abs() < 1e-4, "unclipped surrogate should be 2.0, got {surr_unclipped}");
    assert!((loss_unclipped.item() - (-2.0)).abs() < 1e-4, "unclipped loss should be -2.0, got {}", loss_unclipped.item());
    loss_unclipped.backward();
    let grad_unclipped = logits.grad().expect("logits must have grad");
    assert!(grad_unclipped.iter().any(|&g| g.abs() > 1e-4), "unclipped rollout must have non-zero grad");

    // Случай 2: clipped (ratio > 1 + eps => ratio = 5.0, clip_eps = 0.2)
    // Устанавливаем old_log_prob гораздо ниже curr_log_prob
    let logits_clipped = tl_tensor::Tensor::param(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let rollout_clipped = GrpoRollout {
        token_ids: vec![1, 3],
        prompt_len: 1,
        completion_text: "3".to_string(),
        old_log_probs: vec![curr_log_prob - 2.0], // ratio = exp(2.0) = ~7.39 > 1.2
        reward: 1.0,
        advantage: 2.0,
    };
    let (loss_clipped, surr_clipped) = grpo_completion_loss(&logits_clipped, &rollout_clipped, &grpo_cfg, None);
    assert!((surr_clipped - 2.4).abs() < 1e-4, "clipped surrogate should be 2.4, got {surr_clipped}");
    assert!((loss_clipped.item() - (-2.4)).abs() < 1e-4, "clipped loss should be -2.4, got {}", loss_clipped.item());
    loss_clipped.backward();
    let grad_clipped = logits_clipped.grad().expect("logits must have grad");
    assert!(grad_clipped.iter().all(|&g| g.abs() < 1e-12), "clipped rollout should produce zero gradient");
}

#[test]
fn test_grpo_kl_penalty_participates_in_loss_and_grad() {
    let grpo_cfg = GrpoConfig {
        group_size: 1,
        clip_eps: 0.2,
        kl_coeff: 0.1,
        temperature: 1.0,
        max_new_tokens: 1,
    };

    let logits = tl_tensor::Tensor::param(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);

    // Вычисляем log_prob для выбранного класса 3
    let max_l = 4.0f32;
    let sum_e = (-3.0f32).exp() + (-2.0f32).exp() + (-1.0f32).exp() + 0.0f32.exp();
    let curr_log_prob = 4.0 - max_l - sum_e.ln();

    let rollout = GrpoRollout {
        token_ids: vec![1, 3],
        prompt_len: 1,
        completion_text: "3".to_string(),
        old_log_probs: vec![curr_log_prob],
        reward: 1.0,
        advantage: 0.0, // Нулевое преимущество: весь сигнал идет от KL
    };

    // Случай 1: референсная модель имеет то же распределение (diff = 0 => KL = 0)
    let (loss_zero_kl, surr_zero_kl) = grpo_completion_loss(&logits, &rollout, &grpo_cfg, Some(&[curr_log_prob]));
    assert_eq!(loss_zero_kl.item(), 0.0);
    assert_eq!(surr_zero_kl, 0.0);

    // Случай 2: модель отклонилась от референсной (ref_log_prob = curr_log_prob - 1.0)
    // Тогда diff = -1.0, D_KL = exp(-1.0) - (-1.0) - 1 = e^-1 > 0
    let (loss_penalized, surr_penalized) =
        grpo_completion_loss(&logits, &rollout, &grpo_cfg, Some(&[curr_log_prob - 1.0]));
    assert!(surr_penalized < 0.0, "KL penalty must reduce surrogate objective");
    assert!(loss_penalized.item() > 0.0, "KL penalty must increase loss to minimize");

    loss_penalized.backward();
    let grad = logits.grad().expect("logits must have grad from KL penalty");
    assert!(grad.iter().any(|&g| g.abs() > 1e-4), "KL penalty must generate restoring gradients");
}

#[test]
fn test_grpo_policy_probabilities_distribution_aligned_with_sampling() {
    let cfg = Config {
        vocab_size: 257,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 32,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut Rng::new(99));
    let tok = tl_tokenizer::Tokenizer::from_merges(vec![], &["<|endoftext|>"]);

    let grpo_cfg = GrpoConfig {
        group_size: 2,
        clip_eps: 0.2,
        kl_coeff: 0.0,
        temperature: 0.8,
        max_new_tokens: 3,
    };

    let mut rng = Rng::new(42);
    let mut rollouts = tl_train::generate_group_rollouts(&model, &tok, "hi", None, &grpo_cfg, &mut rng);
    assert!(!rollouts.is_empty());

    // Выставляем фиксированное преимущество 1.5 для проверки шага 0
    let rollout = &mut rollouts[0];
    rollout.advantage = 1.5;

    let full_tokens = &rollout.token_ids;
    let t_total = full_tokens.len();
    assert!(t_total > rollout.prompt_len);

    let logits = model.forward(&full_tokens[..t_total - 1], 1);
    let v = model.cfg.vocab_size;
    let logits_2d = logits.reshape(&[t_total - 1, v]);

    // При согласованном распределении политики на шаге 0 ratio равен строго 1.0,
    // а суррогат без клипирования в точности равен преимуществу (1.5)
    let (_, surr) = grpo_completion_loss(&logits_2d, rollout, &grpo_cfg, None);
    assert!(
        (surr - 1.5).abs() < 1e-4,
        "At step 0 with matching temperature, surrogate must equal advantage 1.5, got {surr}"
    );
}

#[test]
fn test_grpo_gradient_matches_numerical_derivative_of_temperature_softmax() {
    let grpo_cfg = GrpoConfig {
        group_size: 1,
        clip_eps: 0.2,
        kl_coeff: 0.05,
        temperature: 0.7, // Неединичная температура для строгой проверки производной (1/T)
        max_new_tokens: 1,
    };

    let logits_raw = vec![1.2, -0.5, 2.8, 0.4];
    let logits = tl_tensor::Tensor::param(logits_raw.clone(), &[1, 4]);

    // Вычисляем log_prob для выбранного класса 2 при T = 0.7
    let curr_log_prob = tl_train::token_log_prob(&logits_raw, 2, 0.7);

    let rollout = GrpoRollout {
        token_ids: vec![1, 2], // prompt = [1], completion = [2]
        prompt_len: 1,
        completion_text: "2".to_string(),
        old_log_probs: vec![curr_log_prob],
        reward: 1.0,
        advantage: 1.5,
    };

    let ref_log_probs = vec![curr_log_prob - 0.3]; // Отклонение от ref модели для проверки KL градиента

    // 1. Аналитический градиент через autograd
    let (loss, _) = grpo_completion_loss(&logits, &rollout, &grpo_cfg, Some(&ref_log_probs));
    loss.backward();
    let analytical_grad = logits.grad().expect("logits must have grad");

    // 2. Численный градиент через конечные разности: dL/dz_i ~ (L(z+eps) - L(z-eps)) / (2*eps)
    let eps = 1e-3;
    let mut numerical_grad = vec![0.0f32; logits_raw.len()];
    for i in 0..logits_raw.len() {
        let mut pos = logits_raw.clone();
        pos[i] += eps;
        let t_pos = tl_tensor::Tensor::from_vec(pos, &[1, 4]);
        let (loss_pos, _) = grpo_completion_loss(&t_pos, &rollout, &grpo_cfg, Some(&ref_log_probs));

        let mut neg = logits_raw.clone();
        neg[i] -= eps;
        let t_neg = tl_tensor::Tensor::from_vec(neg, &[1, 4]);
        let (loss_neg, _) = grpo_completion_loss(&t_neg, &rollout, &grpo_cfg, Some(&ref_log_probs));

        numerical_grad[i] = (loss_pos.item() - loss_neg.item()) / (2.0 * eps);
    }

    // 3. Сверяем каждый элемент градиента
    for i in 0..logits_raw.len() {
        let diff = (analytical_grad[i] - numerical_grad[i]).abs();
        assert!(
            diff < 1e-3,
            "Gradient mismatch at index {i}: analytical {}, numerical {}, diff {}",
            analytical_grad[i],
            numerical_grad[i],
            diff
        );
    }
}

#[test]
#[should_panic(expected = "GRPO requires finite temperature > 0.0")]
fn test_grpo_config_rejects_zero_temperature() {
    let cfg = GrpoConfig {
        temperature: 0.0,
        ..GrpoConfig::default()
    };
    cfg.validate();
}

#[test]
#[should_panic(expected = "token_log_prob requires finite temperature > 0.0")]
fn test_token_log_prob_rejects_negative_temperature() {
    tl_train::token_log_prob(&[1.0, 2.0], 0, -0.5);
}

#[test]
#[should_panic(expected = "token_log_prob requires finite temperature > 0.0")]
fn test_token_log_prob_rejects_nan_temperature() {
    tl_train::token_log_prob(&[1.0, 2.0], 0, f32::NAN);
}

#[test]
fn test_grpo_trainer_end_to_end_and_prompts_loading() {
    let tmp_dir = std::env::temp_dir().join("grpo_test_run");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let prompts_file = tmp_dir.join("prompts.jsonl");
    std::fs::write(
        &prompts_file,
        "{\"prompt\": \"What is 1+1? <think>\", \"target\": \"2\"}\n\
         {\"question\": \"What is the capital of France? <think>\", \"answer\": \"Paris\"}\n\
         Raw text prompt without json\n",
    )
    .unwrap();

    let prompts = tl_train::load_grpo_prompts(&prompts_file).expect("loads prompts");
    assert_eq!(prompts.len(), 3);
    assert_eq!(prompts[0].0, "What is 1+1? <think>");
    assert_eq!(prompts[0].1.as_deref(), Some("2"));
    assert_eq!(prompts[1].0, "What is the capital of France? <think>");
    assert_eq!(prompts[1].1.as_deref(), Some("Paris"));
    assert_eq!(prompts[2].0, "Raw text prompt without json");
    assert_eq!(prompts[2].1, None);

    let tok_corpus = "What is 1+1? 2 Paris capital <think> </think> <|endoftext|>";
    let tok = tl_tokenizer::Tokenizer::train(
        tok_corpus,
        260,
        &["<think>", "</think>", "<|endoftext|>"],
        false,
    );

    let mut cfg = tl_model::Config::debug(tok.vocab_size());
    cfg.d_model = 32;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.d_ff = 64;
    cfg.max_seq_len = 128;

    let model = tl_model::Model::new(cfg, &mut tl_tensor::Rng::new(10));

    let grpo_cfg = GrpoConfig {
        group_size: 2,
        clip_eps: 0.2,
        kl_coeff: 0.01,
        temperature: 0.8,
        max_new_tokens: 4,
    };

    let train_cfg = tl_train::GrpoTrainConfig {
        steps: 2,
        lr: 1e-4,
        weight_decay: 0.0,
        clip_grad: 1.0,
        log_every: 1,
        eval_every: 2,
        out_dir: tmp_dir.clone(),
        seed: 42,
    };

    let mut logged_steps = Vec::new();
    let res = tl_train::train_grpo(
        &model,
        None,
        &tok,
        &prompts,
        &grpo_cfg,
        &train_cfg,
        |step, loss, reward| {
            logged_steps.push((step, loss, reward));
        },
    );

    assert!(res.is_ok(), "GRPO training failed: {:?}", res);
    assert_eq!(logged_steps.len(), 2);
    assert!(tmp_dir.join("grpo_log.csv").exists());
    assert!(tmp_dir.join("grpo_last.tlm").exists());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

use tl_model::{greedy_no_repeat, Config, ContinuousBatchEngine, Model, SamplingParams, Session};
use tl_tensor::Rng;

#[test]
fn continuous_batching_dynamic_requests_match_sequential_ground_truth() {
    let mut rng = Rng::new(42);
    let cfg = Config {
        vocab_size: 25,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 128,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        final_logit_soft_cap: None,
        attn_logit_soft_cap: None,
        copy_head: false,
        qkv_bias: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut rng);

    // 1. Опорная (ground-truth) генерация через стандартную Session для 3 разных промптов
    let prompt1 = vec![3, 7, 12, 18];
    let prompt2 = vec![1, 5, 9, 14, 20, 22];
    let prompt3 = vec![4, 8, 11, 15, 19];

    let ground_truth = |prompt: &[usize], count: usize| -> Vec<usize> {
        let mut s = Session::new(&model);
        let mut l = s.feed(prompt);
        let mut out = Vec::new();
        for _ in 0..count {
            let tok = greedy_no_repeat(&l, &out);
            out.push(tok);
            l = s.feed(&[tok]);
        }
        out
    };

    let expected1 = ground_truth(&prompt1, 8);
    let expected2 = ground_truth(&prompt2, 4); // завершится раньше
    let expected3 = ground_truth(&prompt3, 6);

    // 2. Движок непрерывного батчинга с PagedAttention (размер блока 4 токена)
    let block_size = 4;
    let mut engine = ContinuousBatchEngine::new(&model, 64, block_size, 4);

    let id1 = engine.add_request(
        &prompt1,
        SamplingParams {
            max_new_tokens: 8,
            stop_tokens: vec![],
            temperature: 0.0,
        },
    );

    let id2 = engine.add_request(
        &prompt2,
        SamplingParams {
            max_new_tokens: 4,
            stop_tokens: vec![],
            temperature: 0.0,
        },
    );

    let initial_free = engine.free_blocks();
    assert_eq!(engine.free_blocks(), 64);
    assert_eq!(engine.waiting_count(), 2);
    assert_eq!(engine.running_count(), 0);
    assert!(engine.has_pending());

    // Запускаем первые 3 шага планировщика
    for _ in 0..3 {
        engine.step();
    }
    assert_eq!(engine.waiting_count(), 0);
    assert_eq!(engine.running_count(), 2);
    assert!(engine.free_blocks() < initial_free);

    // Динамически вливаем 3-й запрос прямо посреди выполнения генерации!
    let id3 = engine.add_request(
        &prompt3,
        SamplingParams {
            max_new_tokens: 6,
            stop_tokens: vec![],
            temperature: 0.0,
        },
    );

    // Выполняем планировщик до полного завершения всех запросов
    engine.run_all();

    // Проверяем результаты
    let out1 = engine.get_finished_output(id1).expect("id1 output");
    let out2 = engine.get_finished_output(id2).expect("id2 output");
    let out3 = engine.get_finished_output(id3).expect("id3 output");

    assert_eq!(
        out1,
        expected1.as_slice(),
        "Continuous batching output for request 1 must match ground truth"
    );
    assert_eq!(
        out2,
        expected2.as_slice(),
        "Continuous batching output for request 2 must match ground truth"
    );
    assert_eq!(
        out3,
        expected3.as_slice(),
        "Continuous batching output for dynamically joined request 3 must match ground truth"
    );

    // Все блоки памяти должны быть освобождены обратно в пул!
    assert_eq!(
        engine.free_blocks(),
        initial_free,
        "All blocks must be cleanly returned to BlockPool upon sequence completion"
    );
    assert_eq!(engine.running_count(), 0);
    assert_eq!(engine.waiting_count(), 0);
}

#[test]
fn continuous_batching_stops_on_stop_token_and_frees_memory() {
    let mut rng = Rng::new(123);
    let cfg = Config {
        vocab_size: 20,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 64,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        final_logit_soft_cap: None,
        attn_logit_soft_cap: None,
        copy_head: false,
        qkv_bias: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut rng);

    let prompt = vec![2, 6, 10];
    let mut s = Session::new(&model);
    let l = s.feed(&prompt);
    let first_pred = greedy_no_repeat(&l, &[]);

    let mut engine = ContinuousBatchEngine::new(&model, 32, 4, 2);
    let initial_free = engine.free_blocks();

    // Добавляем запрос со стоп-токеном, равным первому предсказанному токену
    let id = engine.add_request(
        &prompt,
        SamplingParams {
            max_new_tokens: 10,
            stop_tokens: vec![first_pred],
            temperature: 0.0,
        },
    );

    let outputs = engine.run_all();
    let finish_step = outputs.iter().find(|o| o.id == id && o.finish_reason.is_some());
    assert!(finish_step.is_some(), "Request should finish on stop token");

    // Память возвращена
    assert_eq!(engine.free_blocks(), initial_free);
}

#[test]
fn continuous_batching_zero_max_tokens_and_empty_prompt_safety() {
    let mut rng = Rng::new(555);
    let cfg = Config {
        vocab_size: 20,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 64,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        final_logit_soft_cap: None,
        attn_logit_soft_cap: None,
        copy_head: false,
        qkv_bias: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut rng);
    let mut engine = ContinuousBatchEngine::new(&model, 32, 4, 2);

    // 1. Проверяем безопасный отказ при пустом промпте
    assert!(engine.try_add_request(&[], SamplingParams::default()).is_err());

    // 2. Проверяем корректное завершение при max_new_tokens == 0
    let id = engine.add_request(
        &[1, 2, 3],
        SamplingParams {
            max_new_tokens: 0,
            stop_tokens: vec![],
            temperature: 0.0,
        },
    );
    let outs = engine.run_all();
    let finish_step = outs.iter().find(|o| o.id == id && o.finish_reason.is_some()).unwrap();
    assert_eq!(finish_step.finish_reason, Some(tl_model::FinishReason::Length));
    assert_eq!(finish_step.token, None);
    assert_eq!(engine.get_finished_output(id), Some([].as_slice()));
}

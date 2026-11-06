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
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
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
    let finish_step = outputs.iter().find(|o| o.id == id && o.finish_reason.is_some()).expect("Request should finish on stop token");
    assert_eq!(finish_step.finish_reason, Some(tl_model::FinishReason::Stop(first_pred)));
    assert_eq!(finish_step.token, None, "Stop token must NOT be emitted in token output stream");

    // Память возвращена
    assert_eq!(engine.free_blocks(), initial_free);
}

#[test]
fn continuous_batching_temperature_sampling_support() {
    let mut rng = Rng::new(888);
    let cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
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
    let prompt = vec![1, 3, 5];

    let mut engine = ContinuousBatchEngine::new(&model, 32, 4, 2);
    let id_greedy = engine.add_request(
        &prompt,
        SamplingParams {
            max_new_tokens: 8,
            stop_tokens: vec![],
            temperature: 0.0,
        },
    );
    let id_temp = engine.add_request(
        &prompt,
        SamplingParams {
            max_new_tokens: 8,
            stop_tokens: vec![],
            temperature: 1.5,
        },
    );

    let _ = engine.run_all();
    let out_greedy = engine.get_finished_output(id_greedy).expect("greedy out");
    let out_temp = engine.get_finished_output(id_temp).expect("temp out");

    assert_eq!(out_greedy.len(), 8);
    assert_eq!(out_temp.len(), 8);
}

#[test]
fn continuous_batching_zero_max_tokens_and_empty_prompt_safety() {
    let mut rng = Rng::new(555);
    let cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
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

#[test]
fn continuous_batching_cancellation_and_quantized_support() {
    use tl_model::QuantizedModel;

    let mut rng = Rng::new(777);
    let cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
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
    let qmodel = QuantizedModel::from_model(&model);

    // Создаём движок непрерывного батчинга на квантованной модели через типаж PagedForwardModel!
    let mut engine = ContinuousBatchEngine::new(&qmodel, 32, 4, 2);
    let initial_free = engine.free_blocks();

    // 1. Добавление с явным ID
    engine
        .try_add_request_with_id(
            1001,
            &[1, 2, 3],
            SamplingParams {
                max_new_tokens: 10,
                stop_tokens: vec![],
                temperature: 0.0,
            },
        )
        .unwrap();
    engine
        .try_add_request_with_id(
            1002,
            &[4, 5, 6],
            SamplingParams {
                max_new_tokens: 10,
                stop_tokens: vec![],
                temperature: 0.0,
            },
        )
        .unwrap();

    // 2. Отмена запроса в очереди ожидания
    assert!(engine.cancel_request(1002));
    assert!(!engine.cancel_request(9999)); // Несуществующий ID
    assert_eq!(engine.waiting_count(), 1);

    // 3. Шаг планировщика: перевод 1001 в running и выделение страниц
    engine.step();
    assert_eq!(engine.running_count(), 1);
    assert!(engine.free_blocks() < initial_free);

    // 4. Отмена активного запроса прямо во время генерации освобождает страницы
    assert!(engine.cancel_request(1001));
    assert_eq!(engine.running_count(), 0);
    assert_eq!(engine.free_blocks(), initial_free);

    // 5. Проверка cancel_all
    engine
        .try_add_request_with_id(2001, &[1, 2], SamplingParams::default())
        .unwrap();
    engine
        .try_add_request_with_id(2002, &[3, 4], SamplingParams::default())
        .unwrap();
    engine.step(); // переводит 2001 и 2002 в running
    engine.cancel_all();
    assert_eq!(engine.running_count(), 0);
    assert_eq!(engine.waiting_count(), 0);
    assert_eq!(engine.free_blocks(), initial_free);
}

#[test]
fn continuous_batching_chunked_prefill_multiple_steps() {
    let mut rng = Rng::new(888);
    let cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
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
    // Ограничиваем чанк префилла до 3 токенов за шаг
    engine.max_prefill_per_step = 3;

    let prompt = vec![1, 2, 3, 4, 5, 6, 7]; // 7 токенов: чанки 3, 3, 1 + decode
    let id = engine.add_request(
        &prompt,
        SamplingParams {
            max_new_tokens: 2,
            stop_tokens: vec![],
            temperature: 0.0,
        },
    );

    // Шаг 1: prefill токенов 0..3 (нет токена вывода)
    let out1 = engine.step();
    assert_eq!(out1.len(), 1);
    assert_eq!(out1[0].id, id);
    assert_eq!(out1[0].token, None);
    assert_eq!(out1[0].finish_reason, None);

    // Шаг 2: prefill токенов 3..6 (нет токена вывода)
    let out2 = engine.step();
    assert_eq!(out2.len(), 1);
    assert_eq!(out2[0].id, id);
    assert_eq!(out2[0].token, None);
    assert_eq!(out2[0].finish_reason, None);

    // Шаг 3: prefill токена 6 (последний) и декодирование 1-го токена
    let out3 = engine.step();
    assert_eq!(out3.len(), 1);
    assert_eq!(out3[0].id, id);
    assert!(out3[0].token.is_some());
    assert_eq!(out3[0].finish_reason, None);

    // Шаг 4: декодирование 2-го токена и завершение по Length
    let out4 = engine.step();
    assert_eq!(out4.len(), 1);
    assert_eq!(out4[0].id, id);
    assert!(out4[0].token.is_some());
    assert_eq!(out4[0].finish_reason, Some(tl_model::FinishReason::Length));
}

#[test]
fn continuous_batching_memory_pressure_and_finished_cleanup() {
    let mut rng = Rng::new(999);
    let cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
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

    // Выделяем ровно 2 блока в пуле памяти
    let mut engine = ContinuousBatchEngine::new(&model, 2, 4, 2);
    assert_eq!(engine.free_blocks(), 2);

    // Добавляем 1-й запрос и запускаем его
    engine.add_request(&[1, 2], SamplingParams { max_new_tokens: 2, stop_tokens: vec![], temperature: 0.0 });
    engine.step(); // Выделяет 2 блока под 2 слоя 1-го запроса, генерирует 1-й токен
    assert_eq!(engine.free_blocks(), 0);

    // Добавляем 2-й запрос при нехватке свободных блоков (free == 0 < 2)
    engine.add_request(&[3, 4], SamplingParams { max_new_tokens: 1, stop_tokens: vec![], temperature: 0.0 });
    assert_eq!(engine.waiting_count(), 1);
    assert_eq!(engine.running_count(), 1);

    // Шаг 2: 2-й запрос не может стартовать (free < 2), 1-й запрос завершается и освобождает блоки
    engine.step();
    assert_eq!(engine.free_blocks(), 2);
    assert_eq!(engine.running_count(), 0);
    assert_eq!(engine.waiting_count(), 1);

    // Шаг 3: теперь блоки свободны (free == 2), 2-й запрос принимается в running и завершается
    engine.step();
    assert_eq!(engine.running_count(), 0);
    assert_eq!(engine.waiting_count(), 0);
    assert_eq!(engine.free_blocks(), 2);

    engine.step();
    assert_eq!(engine.running_count(), 0);
    assert_eq!(engine.free_blocks(), 2);

    // Проверяем drain_finished
    let drained = engine.drain_finished();
    assert_eq!(drained.len(), 2);
    assert!(engine.drain_finished().is_empty());

    // Проверяем ограничение буфера finished (128 запросов) для серверов 24/7 (O(1) RAM)
    let mut big_engine = ContinuousBatchEngine::new(&model, 16, 4, 16);
    for i in 0..140 {
        big_engine.add_request(&[1, 2], SamplingParams { max_new_tokens: 0, stop_tokens: vec![], temperature: 0.0 });
        if i % 10 == 0 {
            big_engine.step();
        }
    }
    big_engine.run_all();
    let final_drained = big_engine.drain_finished();
    assert_eq!(final_drained.len(), 128, "Хранилище finished должно быть ограничено 128 элементами");
}

#[test]
fn continuous_batching_with_trait_references_and_box() {
    use tl_model::PagedForwardModel;

    let mut rng = Rng::new(123);
    let cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 64,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        final_logit_soft_cap: None,
        attn_logit_soft_cap: None,
        copy_head: false,
        qkv_bias: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut rng);

    // 1. Проверяем &Model реализацию
    let model_ref: &Model = &model;
    let mut pool = tl_model::BlockPool::new(4, 4, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut cache = tl_model::PagedKvCache::new(&cfg, 4);
    let l_ref = model_ref.forward_paged_step(1, &mut cache, &mut pool);
    assert_eq!(l_ref.len(), 20);

    // 2. Проверяем Box<Model> реализацию
    let boxed_model = Box::new(model);
    let mut pool2 = tl_model::BlockPool::new(4, 4, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut cache2 = tl_model::PagedKvCache::new(&cfg, 4);
    let l_box = boxed_model.forward_paged_step(1, &mut cache2, &mut pool2);
    assert_eq!(l_box.len(), 20);
    assert_eq!(l_ref, l_box);

    // 3. ContinuousBatchEngine поверх Box<Model>
    let mut engine = ContinuousBatchEngine::new(&boxed_model, 16, 4, 2);
    let id = engine.add_request(&[1, 2], SamplingParams { max_new_tokens: 1, stop_tokens: vec![], temperature: 0.0 });
    let outs = engine.run_all();
    assert!(outs.iter().any(|o| o.id == id && o.finish_reason.is_some()));
}

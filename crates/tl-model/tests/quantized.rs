use tl_model::{Config, KvCache, Model, QuantizedModel};
use tl_tensor::Rng;

fn test_config() -> Config {
    Config {
        vocab_size: 64,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2, // GQA 2:1
        d_ff: 128,
        max_seq_len: 128,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: true,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    }
}

#[test]
fn quantized_model_inference_matches_standard_model() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(1234));
    let qmodel = QuantizedModel::from_model(&model);

    let prompt = vec![5, 12, 23, 42];

    // Стандартный forward в Model
    let full_logits = model.next_token_logits(&prompt);

    // Инференс в QuantizedModel через forward_step
    let mut cache = KvCache::new(&cfg);
    let mut q_logits = vec![0.0f32; cfg.vocab_size];

    for (pos, &tok) in prompt.iter().enumerate() {
        qmodel.forward_step(tok, &mut cache, pos, &mut q_logits);
    }

    // Проверяем близость логитов (квантование Q4_0 даёт небольшую допустимую погрешность)
    let mut max_diff = 0.0f32;
    for (a, b) in full_logits.iter().zip(&q_logits) {
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }

    // Косинусное сходство между векторами логитов
    let dot: f32 = full_logits.iter().zip(&q_logits).map(|(a, b)| a * b).sum();
    let norm_a: f32 = full_logits.iter().map(|a| a * a).sum::<f32>().sqrt();
    let norm_b: f32 = q_logits.iter().map(|b| b * b).sum::<f32>().sqrt();
    let cos_sim = dot / (norm_a * norm_b);
    println!("Q4_0 vs FP32 logits cosine similarity: {cos_sim:.5}, max_diff: {max_diff:.5}");

    // Косинусное сходство логитов при Q4_0 превышает 0.99
    assert!(cos_sim > 0.98, "cosine similarity {cos_sim} too low");
    assert!(max_diff < 0.35, "max logit difference is too large: {max_diff}");

    // Генерация в QuantizedModel
    let generated = qmodel.generate(&prompt, 10, None);
    assert_eq!(generated.len(), 10);
}

#[test]
fn lora_adapter_modifies_linear_output() {
    use tl_model::quantized::{LoraAdapter, QuantizedLinearQ4};
    use tl_tensor::QuantizedMatrixQ4;

    let in_dim = 64;
    let out_dim = 32;
    let weights = vec![0.1f32; in_dim * out_dim];
    let qmat = QuantizedMatrixQ4::from_f32(in_dim, out_dim, &weights);
    let mut linear = QuantizedLinearQ4::new(qmat, None);

    let x = vec![1.0f32; in_dim];
    let mut out_base = vec![0.0f32; out_dim];
    linear.matvec(&x, &mut out_base);

    // Добавляем LoRA с рангом 4
    let r = 4;
    let alpha = 8.0f32;
    let mut lora = LoraAdapter::new(in_dim, out_dim, r, alpha);
    lora.a.fill(0.05);
    lora.b.fill(0.05);

    linear = linear.with_lora(lora);
    let mut out_lora = vec![0.0f32; out_dim];
    linear.matvec(&x, &mut out_lora);

    // LoRA должна сдвинуть выходной вектор в положительную сторону
    for (base, with_lora) in out_base.iter().zip(&out_lora) {
        assert!(*with_lora > *base, "LoRA output must add delta");
    }
}

#[test]
fn adaptive_bypass_tau_works() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel_standard = QuantizedModel::from_model(&model);
    let qmodel_bypass = QuantizedModel::from_model(&model).with_bypass_tau(0.5);

    let prompt = [1, 2, 3];
    let mut cache_std = KvCache::new(&cfg);
    let mut cache_byp = KvCache::new(&cfg);
    let mut logits_std = vec![0.0f32; cfg.vocab_size];
    let mut logits_byp = vec![0.0f32; cfg.vocab_size];

    for (pos, &tok) in prompt.iter().enumerate() {
        qmodel_standard.forward_step(tok, &mut cache_std, pos, &mut logits_std);
        qmodel_bypass.forward_step(tok, &mut cache_byp, pos, &mut logits_byp);
    }

    assert_eq!(logits_std.len(), cfg.vocab_size);
    assert_eq!(logits_byp.len(), cfg.vocab_size);
    assert!(!logits_byp.iter().any(|v| v.is_nan()));
}

#[test]
fn quantized_session_attention_sinks_evicts_streaming() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel = QuantizedModel::from_model(&model);
    let mut session = tl_model::QuantizedSession::new(&qmodel);

    // Скармливаем больше токенов, чем окно
    let tokens = vec![5; 30];
    session.feed(&tokens);
    assert_eq!(session.tokens().len(), 30);
    assert_eq!(session.cache.len(), 30);

    // Применяем Attention Sinks (4 якоря + 10 токенов окно = 14)
    session.evict_streaming(4, 10);
    assert_eq!(session.cache.len(), 14);
    assert_eq!(session.tokens().len(), 14);

    // Модель продолжает работать корректно после вытеснения
    let logits = session.feed(&[42]);
    assert_eq!(session.cache.len(), 15);
    assert_eq!(session.tokens().len(), 15);
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(!logits.iter().any(|v| v.is_nan()));
}

#[test]
fn quantized_session_bounds_tokens_and_clears_logits_on_rollback() {
    let mut cfg = test_config();
    cfg.max_seq_len = 16;
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel = QuantizedModel::from_model(&model);
    let mut session = tl_model::QuantizedSession::new(&qmodel);

    // Скармливаем 40 токенов при max_seq_len = 16
    for i in 0..40 {
        session.feed(&[i % 50]);
    }

    // История сессии и KV-кэш должны оставаться строго ограниченными O(1) памяти
    assert!(session.tokens().len() <= 16, "tokens len must be <= 16, got {}", session.tokens().len());
    assert_eq!(session.tokens().len(), session.cache.len(), "tokens and cache must be synchronized");
    assert!(session.last_logits.is_some(), "last_logits must be populated after feed");

    // Откат должен сбросить last_logits и синхронно сократить токены и кэш
    let target_len = session.tokens().len() - 3;
    session.rollback(target_len);
    assert_eq!(session.tokens().len(), target_len);
    assert_eq!(session.cache.len(), target_len);
    assert!(session.last_logits.is_none(), "rollback must clear last_logits to None");

    // Последующий feed должен выполняться корректно
    let logits = session.feed(&[17]);
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(!logits.iter().any(|v| v.is_nan()));
}

#[test]
fn quantized_model_preserves_and_applies_copy_head() {
    let mut cfg = test_config();
    cfg.copy_head = true;
    let model = Model::new(cfg.clone(), &mut Rng::new(123));
    let qmodel = QuantizedModel::from_model(&model);

    assert!(qmodel.cfg.copy_head);
    assert!(qmodel.copy.is_some(), "QuantizedModel must retain CopyHead from Model");

    // Инференс через QuantizedSession с CopyHead
    let mut session = tl_model::QuantizedSession::new(&qmodel);
    let prompt = vec![1, 2, 3, 4, 1, 2];
    let logits = session.feed(&prompt);
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(!logits.iter().any(|v| v.is_nan()));
    assert_eq!(session.cache.copy_cache().len(), prompt.len());

    // Сохранение и загрузка через save_quantized / load_stream
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("quantized-copy.tlm");
    model.save_quantized_q4(&path).unwrap();
    let loaded_qmodel = QuantizedModel::load(&path).unwrap();
    assert!(loaded_qmodel.cfg.copy_head);
    assert!(loaded_qmodel.copy.is_some());

    let mut loaded_session = tl_model::QuantizedSession::new(&loaded_qmodel);
    let loaded_logits = loaded_session.feed(&prompt);
    assert_eq!(loaded_logits.len(), cfg.vocab_size);
    for (&a, &b) in logits.iter().zip(&loaded_logits) {
        assert!((a - b).abs() < 1e-4, "CopyHead quantized save/load logits mismatch: {a} vs {b}");
    }
}

#[test]
fn quantized_session_speculative_lookup_roundtrip() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel = QuantizedModel::from_model(&model);
    let mut session = tl_model::QuantizedSession::new(&qmodel);

    session.feed(&[1, 2, 3, 4, 1, 2]);
    let (out, steps) = session.generate_with_lookup_cb(5, None, 2, 3, |_| {});
    assert_eq!(out.len(), 5);
    assert!(steps > 0);
}

#[test]
fn quantized_session_prefix_caching_matches_fresh_feed() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel = QuantizedModel::from_model(&model);

    let system_prompt = vec![10, 20, 30, 40, 50];
    let query_suffix = vec![7, 8, 9];
    let full_prompt: Vec<usize> = system_prompt.iter().chain(&query_suffix).copied().collect();

    // 1. Прямой прогон без кэша
    let mut fresh_session = tl_model::QuantizedSession::new(&qmodel);
    let fresh_logits = fresh_session.feed(&full_prompt);

    // 2. Прогон через Prefix Caching
    let mut prefix_cache = tl_model::PrefixKvCache::new(4096);

    // Первый запрос: сохраняет системный промпт
    let mut session1 = tl_model::QuantizedSession::new(&qmodel);
    let _ = session1.feed_with_prefix_cache(&mut prefix_cache, &system_prompt);
    assert_eq!(prefix_cache.len(), 1);

    // Второй запрос с тем же системным промптом + новым суффиксом
    let mut session2 = tl_model::QuantizedSession::new(&qmodel);
    let cached_logits = session2.feed_with_prefix_cache(&mut prefix_cache, &full_prompt);

    // Логиты должны совпадать на 100%
    assert_eq!(fresh_logits.len(), cached_logits.len());
    for (a, b) in fresh_logits.iter().zip(&cached_logits) {
        assert!((a - b).abs() < 1e-4, "fresh {a} vs cached {b} differ");
    }
}

#[test]
fn prefix_cache_full_match_returns_identical_logits_to_regular_prefill() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel = QuantizedModel::from_model(&model);

    let prompt = vec![11, 22, 33, 44, 55];

    // 1. Обычный prefill без кэша
    let mut fresh_session = tl_model::QuantizedSession::new(&qmodel);
    let fresh_logits = fresh_session.feed(&prompt);

    // 2. Первый запрос: кэширует prompt
    let mut prefix_cache = tl_model::PrefixKvCache::new(4096);
    let mut session1 = tl_model::QuantizedSession::new(&qmodel);
    let s1_logits = session1.feed_with_prefix_cache(&mut prefix_cache, &prompt);
    assert_eq!(s1_logits, fresh_logits);

    // 3. Второй запрос: ПОЛНОЕ совпадение промпта (suffix.is_empty())
    // Раньше возвращал vec![0.0; vocab_size]
    let mut session2 = tl_model::QuantizedSession::new(&qmodel);
    let full_match_logits = session2.feed_with_prefix_cache(&mut prefix_cache, &prompt);

    assert_eq!(full_match_logits.len(), cfg.vocab_size);
    // Проверяем, что логиты не нулевые
    assert!(!full_match_logits.iter().all(|&v| v == 0.0), "Full match must not return zero logits!");
    assert_eq!(full_match_logits, fresh_logits, "Full prefix cache match must yield identical logits to regular prefill!");
}

#[test]
fn prefix_cache_partial_match_with_copy_head_succeeds_without_panic() {
    let mut cfg = test_config();
    cfg.copy_head = true;
    let model = Model::new(cfg.clone(), &mut Rng::new(77));
    let qmodel = QuantizedModel::from_model(&model);

    let system_prompt = vec![5, 10, 15, 20, 25];
    let new_prompt = vec![5, 10, 15, 20, 25, 30, 35]; // Частичное совпадение префикса (5 из 7)

    // 1. Обычный prefill без кэша
    let mut fresh_session = tl_model::QuantizedSession::new(&qmodel);
    let fresh_logits = fresh_session.feed(&new_prompt);

    // 2. Инициализируем префиксный кэш
    let mut prefix_cache = tl_model::PrefixKvCache::new(4096);
    let mut s1 = tl_model::QuantizedSession::new(&qmodel);
    s1.feed_with_prefix_cache(&mut prefix_cache, &system_prompt);

    // 3. Запрос с частичным совпадением и включенной CopyHead
    // Раньше паниковал из-за kv.truncate(match_len, 0) -> empty copy.k slice
    let mut s2 = tl_model::QuantizedSession::new(&qmodel);
    let cached_logits = s2.feed_with_prefix_cache(&mut prefix_cache, &new_prompt);

    assert_eq!(cached_logits.len(), cfg.vocab_size);
    assert!(!cached_logits.iter().any(|v| v.is_nan() || v.is_infinite()));
    assert_eq!(s2.cache.copy_cache().len(), new_prompt.len());
    for (a, b) in fresh_logits.iter().zip(&cached_logits) {
        assert!((a - b).abs() < 1e-4, "CopyHead prefix cached {b} vs fresh {a} differ");
    }
}

#[test]
fn prefix_cache_rollback_preserves_kv_and_copy_cache_lengths() {
    let mut cfg = test_config();
    cfg.copy_head = true;
    let model = Model::new(cfg.clone(), &mut Rng::new(99));
    let qmodel = QuantizedModel::from_model(&model);

    let long_prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let short_query = vec![1, 2, 3, 4, 5, 6]; // Общий префикс 6 токенов

    let mut prefix_cache = tl_model::PrefixKvCache::new(4096);
    let mut s1 = tl_model::QuantizedSession::new(&qmodel);
    s1.feed_with_prefix_cache(&mut prefix_cache, &long_prompt);

    // Ищем совпадение для более короткого запроса (требует отката кэша с 10 до 6)
    let (match_len, truncated_kv, _) = prefix_cache
        .match_longest_for_model(qmodel.model_id(), &short_query)
        .expect("should match 6 tokens");

    assert_eq!(match_len, 6);
    assert_eq!(truncated_kv.len(), 6);
    assert_eq!(truncated_kv.copy_cache().len(), 6);
    assert_eq!(truncated_kv.copy_cache().ids(), &[1, 2, 3, 4, 5, 6]);
    // Проверяем, что вектор ключей CopyCache также корректно обрезан до 6 * head_dim (а не 0!)
    assert_eq!(
        truncated_kv.copy_cache().len() * cfg.head_dim(),
        6 * cfg.head_dim()
    );
}

#[test]
fn prefix_cache_isolates_different_models_by_model_id() {
    let cfg1 = test_config();
    let mut cfg2 = test_config();
    cfg2.n_layers = 4; // Другая архитектура

    let model1 = Model::new(cfg1.clone(), &mut Rng::new(1));
    let qmodel1 = QuantizedModel::from_model(&model1);

    let model2 = Model::new(cfg2.clone(), &mut Rng::new(2));
    let qmodel2 = QuantizedModel::from_model(&model2);

    assert_ne!(qmodel1.model_id(), qmodel2.model_id());

    // 2. Две модели с СОВЕРШЕННО ОДИНАКОВОЙ конфигурацией, но РАЗНЫМИ весами (дообучение / разные чекпоинты)
    let model1_base = Model::new(cfg1.clone(), &mut Rng::new(100));
    let qmodel1_base = QuantizedModel::from_model(&model1_base);

    let model1_finetuned = Model::new(cfg1.clone(), &mut Rng::new(200));
    let qmodel1_finetuned = QuantizedModel::from_model(&model1_finetuned);

    // Архитектура совпадает, но отпечатки весов и model_id() обязаны различаться!
    assert_eq!(qmodel1_base.cfg.model_id(), qmodel1_finetuned.cfg.model_id());
    assert_ne!(qmodel1_base.weights_fingerprint(), qmodel1_finetuned.weights_fingerprint());
    assert_ne!(qmodel1_base.model_id(), qmodel1_finetuned.model_id());

    let mut prefix_cache = tl_model::PrefixKvCache::new(4096);
    let prompt = vec![1, 2, 3, 4];

    let mut s1 = tl_model::QuantizedSession::new(&qmodel1_base);
    s1.feed_with_prefix_cache(&mut prefix_cache, &prompt);

    // Запрос от дообученной qmodel1_finetuned не должен забрать кэш базовой модели!
    let matched_same_arch = prefix_cache
        .match_longest_for_model(qmodel1_finetuned.model_id(), &prompt)
        .map_or(0, |(m, _, _)| m);
    assert_eq!(matched_same_arch, 0, "Fine-tuned model must not reuse prefix cache from base model despite same config!");

    // Запрос от qmodel2 также изолирован
    let matched = prefix_cache
        .match_longest_for_model(qmodel2.model_id(), &prompt)
        .map_or(0, |(m, _, _)| m);

    assert_eq!(matched, 0, "Model 2 must not reuse prefix cache from Model 1!");
}

#[test]
fn prefix_cache_isolates_models_differing_only_in_deep_layers() {
    let mut cfg = test_config();
    cfg.n_layers = 3;
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel_a = QuantizedModel::from_model(&model);
    let mut qmodel_b = QuantizedModel::from_model(&model);

    // До модификации веса идентичны
    assert_eq!(qmodel_a.weights_fingerprint(), qmodel_b.weights_fingerprint());
    assert_eq!(qmodel_a.model_id(), qmodel_b.model_id());

    // Модифицируем ТОЛЬКО слой 1 (не эмбеддинги, не слой 0, не финальную норму)
    // Изменяем квантованный вес в blocks[1].wo
    if let tl_model::AnyQuantizedMatrix::Q4(qm) = &mut qmodel_b.blocks[1].wo.weight {
        qm.blocks[0].qs[0] ^= 0xFF; // изменяем фактическое квантованное значение
    } else {
        panic!("expected Q4 matrix in quantized block");
    }
    qmodel_b.invalidate_model_id();

    // Отпечатки весов и model_id обязаны измениться!
    assert_ne!(
        qmodel_a.weights_fingerprint(),
        qmodel_b.weights_fingerprint(),
        "Modification in layer 1 must change weights_fingerprint"
    );
    assert_ne!(
        qmodel_a.model_id(),
        qmodel_b.model_id(),
        "Modification in layer 1 must change model_id"
    );

    // Проверяем изоляцию в PrefixKvCache
    let mut cache = tl_model::PrefixKvCache::new(4096);
    let prompt = vec![1, 2, 3];
    let mut s_a = tl_model::QuantizedSession::new(&qmodel_a);
    s_a.feed_with_prefix_cache(&mut cache, &prompt);

    // qmodel_b не должен захватить кэш от qmodel_a
    let matched = cache
        .match_longest_for_model(qmodel_b.model_id(), &prompt)
        .map_or(0, |(m, _, _)| m);
    assert_eq!(matched, 0, "Model B must not reuse prefix cache of Model A when layer 1 weights differ!");
}

#[test]
fn quantized_model_handles_zero_n_kv_heads_and_scratch_buffer_resizing() {
    // 1. Модель с n_kv_heads = 0 (должна корректно fallback на MHA n_heads без деления на ноль)
    let mut cfg1 = test_config();
    cfg1.n_kv_heads = 0;
    cfg1.d_ff = 64;
    let model1 = Model::new(cfg1.clone(), &mut Rng::new(10));
    let qmodel1 = QuantizedModel::from_model(&model1);
    let mut s1 = tl_model::QuantizedSession::new(&qmodel1);
    let l1 = s1.feed(&[1, 2, 3]);
    assert_eq!(l1.len(), cfg1.vocab_size);

    // 2. Вторая модель на том же потоке с тем же d_model, но другим d_ff (128 вместо 64)
    // Проверяет, что thread_local scratch корректно перевыделяет буферы FFN
    let mut cfg2 = test_config();
    cfg2.d_ff = 128;
    let model2 = Model::new(cfg2.clone(), &mut Rng::new(20));
    let qmodel2 = QuantizedModel::from_model(&model2);
    let mut s2 = tl_model::QuantizedSession::new(&qmodel2);
    let l2 = s2.feed(&[4, 5, 6]);
    assert_eq!(l2.len(), cfg2.vocab_size);
}

#[test]
fn prefix_cache_fingerprint_covers_copy_head_and_all_parameters() {
    let mut cfg = test_config();
    cfg.copy_head = true;
    let model = Model::new(cfg.clone(), &mut Rng::new(1234));
    let qmodel_base = QuantizedModel::from_model(&model);
    let base_fp = qmodel_base.weights_fingerprint();

    // 1. Изменение gate.weight
    {
        let mut qm = qmodel_base.clone();
        let copy = qm.copy.as_mut().unwrap();
        let mut d = copy.gate.weight.data().to_vec();
        d[0] += 0.5;
        copy.gate.weight = tl_tensor::Tensor::from_vec(d, copy.gate.weight.shape());
        assert_ne!(qm.weights_fingerprint(), base_fp, "copy.gate.weight must affect fingerprint");
    }

    // 2. Изменение gate.bias
    {
        let mut qm = qmodel_base.clone();
        let copy = qm.copy.as_mut().unwrap();
        copy.gate.bias = Some(tl_tensor::Tensor::from_vec(vec![1.0], &[1]));
        assert_ne!(qm.weights_fingerprint(), base_fp, "copy.gate.bias must affect fingerprint");
    }

    // 3. Изменение wq.weight
    {
        let mut qm = qmodel_base.clone();
        let copy = qm.copy.as_mut().unwrap();
        let mut d = copy.wq.weight.data().to_vec();
        d[0] += 0.5;
        copy.wq.weight = tl_tensor::Tensor::from_vec(d, copy.wq.weight.shape());
        assert_ne!(qm.weights_fingerprint(), base_fp, "copy.wq.weight must affect fingerprint");
    }

    // 4. Изменение wq.bias
    {
        let mut qm = qmodel_base.clone();
        let copy = qm.copy.as_mut().unwrap();
        let out_dim = copy.wq.weight.shape()[1];
        copy.wq.bias = Some(tl_tensor::Tensor::from_vec(vec![0.5; out_dim], &[out_dim]));
        assert_ne!(qm.weights_fingerprint(), base_fp, "copy.wq.bias must affect fingerprint");
    }

    // 5. Изменение wk.weight
    {
        let mut qm = qmodel_base.clone();
        let copy = qm.copy.as_mut().unwrap();
        let mut d = copy.wk.weight.data().to_vec();
        d[0] += 0.5;
        copy.wk.weight = tl_tensor::Tensor::from_vec(d, copy.wk.weight.shape());
        assert_ne!(qm.weights_fingerprint(), base_fp, "copy.wk.weight must affect fingerprint");
    }

    // 6. Изменение wk.bias
    {
        let mut qm = qmodel_base.clone();
        let copy = qm.copy.as_mut().unwrap();
        let out_dim = copy.wk.weight.shape()[1];
        copy.wk.bias = Some(tl_tensor::Tensor::from_vec(vec![0.5; out_dim], &[out_dim]));
        assert_ne!(qm.weights_fingerprint(), base_fp, "copy.wk.bias must affect fingerprint");
    }

    // 7. Проверка для FP32 Model::weights_fingerprint()
    let model_base_fp = model.weights_fingerprint();
    {
        let mut m = model.clone();
        let copy = m.copy.as_mut().unwrap();
        copy.gate.bias = Some(tl_tensor::Tensor::from_vec(vec![1.0], &[1]));
        assert_ne!(m.weights_fingerprint(), model_base_fp, "Model: copy.gate.bias must affect fingerprint");
    }
    {
        let mut m = model.clone();
        let copy = m.copy.as_mut().unwrap();
        let mut d = copy.wq.weight.data().to_vec();
        d[0] += 0.5;
        copy.wq.weight = tl_tensor::Tensor::from_vec(d, copy.wq.weight.shape());
        assert_ne!(m.weights_fingerprint(), model_base_fp, "Model: copy.wq.weight must affect fingerprint");
    }
    {
        let mut m = model.clone();
        let copy = m.copy.as_mut().unwrap();
        let out_dim = copy.wq.weight.shape()[1];
        copy.wq.bias = Some(tl_tensor::Tensor::from_vec(vec![0.5; out_dim], &[out_dim]));
        assert_ne!(m.weights_fingerprint(), model_base_fp, "Model: copy.wq.bias must affect fingerprint");
    }
}

#[test]
fn prefix_cache_fingerprint_covers_k_quant_formats_scales_and_high_bytes() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(1234));
    let qmodel = QuantizedModel::from_model(&model);

    // Q4_K test: заменяем веса слоя на матрицу Q4_K
    {
        use tl_tensor::{BlockQ4_K, QuantizedMatrixQ4_K};
        let mut qm1 = qmodel.clone();
        let qmat = QuantizedMatrixQ4_K {
            in_features: 256,
            out_features: 1,
            blocks: vec![BlockQ4_K::default()],
        };
        qm1.blocks[0].wo.weight = tl_model::AnyQuantizedMatrix::Q4_K(qmat);
        let base_fp = qm1.weights_fingerprint();

        // Модифицируем scales (байт 5, который ранее мог пропускаться)
        let mut qm_scale = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q4_K(m) = &mut qm_scale.blocks[0].wo.weight {
            m.blocks[0].scales[5] = 0xAB;
        }
        assert_ne!(qm_scale.weights_fingerprint(), base_fp, "Q4_K scales must affect fingerprint");

        // Модифицируем qs далеко за пределами первых 8 байт (например, индекс 100)
        let mut qm_qs = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q4_K(m) = &mut qm_qs.blocks[0].wo.weight {
            m.blocks[0].qs[100] = 0xCD;
        }
        assert_ne!(qm_qs.weights_fingerprint(), base_fp, "Q4_K deep qs bytes must affect fingerprint");
    }

    // Q3_K test: заменяем веса слоя на матрицу Q3_K
    {
        use tl_tensor::{BlockQ3_K, QuantizedMatrixQ3_K};
        let mut qm1 = qmodel.clone();
        let qmat = QuantizedMatrixQ3_K {
            in_features: 256,
            out_features: 1,
            blocks: vec![BlockQ3_K::default()],
        };
        qm1.blocks[0].wo.weight = tl_model::AnyQuantizedMatrix::Q3_K(qmat);
        let base_fp = qm1.weights_fingerprint();

        // Модифицируем hmask (ранее пропускался)
        let mut qm_hmask = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q3_K(m) = &mut qm_hmask.blocks[0].wo.weight {
            m.blocks[0].hmask[15] = 0xEF;
        }
        assert_ne!(qm_hmask.weights_fingerprint(), base_fp, "Q3_K hmask must affect fingerprint");

        // Модифицируем scales (ранее пропускался)
        let mut qm_scale = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q3_K(m) = &mut qm_scale.blocks[0].wo.weight {
            m.blocks[0].scales[7] = 0x12;
        }
        assert_ne!(qm_scale.weights_fingerprint(), base_fp, "Q3_K scales must affect fingerprint");

        // Модифицируем qs на позиции 50 (за пределами первых 8 байт)
        let mut qm_qs = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q3_K(m) = &mut qm_qs.blocks[0].wo.weight {
            m.blocks[0].qs[50] = 0x34;
        }
        assert_ne!(qm_qs.weights_fingerprint(), base_fp, "Q3_K deep qs bytes must affect fingerprint");
    }

    // Q6_K test: заменяем веса слоя на матрицу Q6_K
    {
        use tl_tensor::{BlockQ6_K, QuantizedMatrixQ6_K};
        let mut qm1 = qmodel.clone();
        let qmat = QuantizedMatrixQ6_K {
            in_features: 256,
            out_features: 1,
            blocks: vec![BlockQ6_K::default()],
        };
        qm1.blocks[0].wo.weight = tl_model::AnyQuantizedMatrix::Q6_K(qmat);
        let base_fp = qm1.weights_fingerprint();

        // Модифицируем qh (весь массив qh ранее пропускался)
        let mut qm_qh = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q6_K(m) = &mut qm_qh.blocks[0].wo.weight {
            m.blocks[0].qh[30] = 0x56;
        }
        assert_ne!(qm_qh.weights_fingerprint(), base_fp, "Q6_K qh must affect fingerprint");

        // Модифицируем scales (ранее пропускался)
        let mut qm_scale = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q6_K(m) = &mut qm_scale.blocks[0].wo.weight {
            m.blocks[0].scales[10] = 17;
        }
        assert_ne!(qm_scale.weights_fingerprint(), base_fp, "Q6_K scales must affect fingerprint");

        // Модифицируем ql на позиции 80 (за пределами первых 8 байт)
        let mut qm_ql = qm1.clone();
        if let tl_model::AnyQuantizedMatrix::Q6_K(m) = &mut qm_ql.blocks[0].wo.weight {
            m.blocks[0].ql[80] = 0x78;
        }
        assert_ne!(qm_ql.weights_fingerprint(), base_fp, "Q6_K deep ql bytes must affect fingerprint");
    }
}

#[test]
fn test_model_id_caching_and_session_performance() {
    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let qmodel = QuantizedModel::from_model(&model).with_precomputed_model_id();

    let computed_id = qmodel.model_id();
    assert_eq!(qmodel.precomputed_model_id, Some(computed_id));

    // Сессия получает готовый model_id без необходимости повторного прохода по весам
    let mut session = tl_model::QuantizedSession::new(&qmodel);
    assert_eq!(session.model_id(), computed_id);

    // Проверяем возможность ручного переопределения и обновления
    session = session.with_model_id(0xDEADBEEF);
    assert_eq!(session.model_id(), 0xDEADBEEF);

    session.refresh_model_id();
    assert_eq!(session.model_id(), computed_id);

    // FP32 Session аналогично поддерживает precomputed_model_id и feed_with_prefix_cache
    let fp32_model = model.with_precomputed_model_id();
    let mut fp32_session = tl_model::Session::new(&fp32_model);
    assert_eq!(fp32_session.model_id(), fp32_model.model_id());

    let mut cache = tl_model::PrefixKvCache::new(1000);
    let prompt = vec![1, 2, 3];
    let l1 = fp32_session.feed_with_prefix_cache(&mut cache, &prompt);
    assert_eq!(l1.len(), cfg.vocab_size);
    assert_eq!(cache.len(), 1);
}

#[test]
fn test_model_id_auto_memoization_and_invalidation() {
    let cfg = test_config();
    let mut model = Model::new(cfg.clone(), &mut Rng::new(123));

    // 1. При создании модели через Model::new precomputed_model_id отсутствует
    assert_eq!(model.precomputed_model_id.get(), None);

    // 2. Первый вызов model_id() вычисляет и атомарно кэширует значение
    let id1 = model.model_id();
    assert_ne!(id1, 0);

    // Повторные вызовы возвращают кэшированный id мгновенно
    let id2 = model.model_id();
    assert_eq!(id1, id2);

    // 3. Сессия Session::new() переиспользует закэшированный id
    let session = tl_model::Session::new(&model);
    assert_eq!(session.model_id(), id1);

    // 4. QuantizedModel::from_model сразу подготавливает precomputed_model_id
    let mut qmodel = QuantizedModel::from_model(&model);
    assert!(qmodel.precomputed_model_id.is_some());
    let q_id = qmodel.model_id();
    assert_eq!(qmodel.precomputed_model_id, Some(q_id));

    // 5. Изменение RoPE scaling инвалидирует model_id
    let old_id = model.model_id();
    model.set_rope_scaling(Some(tl_model::RopeScaling::linear(2.0)));
    let new_id = model.model_id();
    assert_ne!(old_id, new_id, "Изменение RoPE scaling должно менять model_id");

    // 6. Добавление copy head инвалидирует model_id
    let mut rng = Rng::new(999);
    let model_with_copy = model.clone().with_copy_head(&mut rng);
    assert_ne!(model.model_id(), model_with_copy.model_id(), "Добавление CopyHead должно менять model_id");

    // 7. Ручная инвалидация сбрасывает кэш
    qmodel.invalidate_model_id();
    assert_eq!(qmodel.precomputed_model_id, None);
    let recomputed_q_id = qmodel.model_id();
    assert_eq!(recomputed_q_id, q_id);
}

#[test]
fn quantized_model_paged_step_matches_standard_step() {
    use tl_model::{BlockPool, PagedKvCache};

    let cfg = test_config();
    let model = Model::new(cfg.clone(), &mut Rng::new(4242));
    let qmodel = QuantizedModel::from_model(&model);

    let prompt = vec![3, 7, 19, 23, 41];

    // 1. Стандартный пошаговый инференс через KvCache
    let mut std_cache = tl_model::KvCache::new(&cfg);
    let mut std_logits = vec![0.0f32; cfg.vocab_size];
    for (pos, &tok) in prompt.iter().enumerate() {
        qmodel.forward_step(tok, &mut std_cache, pos, &mut std_logits);
    }

    // 2. Пошаговый инференс через PagedKvCache и BlockPool
    let mut pool = BlockPool::new(16, 4, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut paged_cache = PagedKvCache::new(&cfg, 4);
    let mut paged_logits = vec![0.0f32; cfg.vocab_size];
    for &tok in &prompt {
        qmodel.forward_paged_step(tok, &mut paged_cache, &mut pool, &mut paged_logits);
    }

    assert_eq!(paged_cache.len(), prompt.len());
    for (i, (&s, &p)) in std_logits.iter().zip(&paged_logits).enumerate() {
        assert!(
            (s - p).abs() < 1e-5,
            "quantized paged logit mismatch at {i}: standard {s} vs paged {p}"
        );
    }

    // 3. Также проверяем через PagedForwardModel типаж
    use tl_model::PagedForwardModel;
    let mut pool_trait = BlockPool::new(16, 4, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut paged_cache_trait = PagedKvCache::new(&cfg, 4);
    let mut trait_logits = Vec::new();
    for &tok in &prompt {
        trait_logits = PagedForwardModel::forward_paged_step(&qmodel, tok, &mut paged_cache_trait, &mut pool_trait);
    }
    assert_eq!(trait_logits.len(), paged_logits.len());
    for (i, (&t, &p)) in trait_logits.iter().zip(&paged_logits).enumerate() {
        assert_eq!(t, p, "PagedForwardModel trait mismatch at {i}");
    }
}

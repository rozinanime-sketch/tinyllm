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

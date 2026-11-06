use tl_model::{causal_mask, Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::{Rng, Tensor};

/// Совсем маленькая модель: быстрые тесты даже в debug-сборке.
fn tiny() -> Config {
    Config {
        vocab_size: 11,
        d_model: 8,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 12,
        max_seq_len: 6,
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
fn parameter_count_matches_formula() {
    let cfg = Config::small(4096);
    let model = Model::new(cfg.clone(), &mut Rng::new(0));
    let (v, d, f, l) = (cfg.vocab_size, cfg.d_model, cfg.d_ff, cfg.n_layers);
    let per_block = 4 * d * d + 3 * d * f + 2 * d;
    assert_eq!(model.num_params(), v * d + l * per_block + d);
    assert_eq!(cfg.num_params(), model.num_params());
    println!("small(4096): {} parameters", model.num_params());
    assert!((4_000_000..4_500_000).contains(&model.num_params()));
}

#[test]
fn forward_shape_and_initial_loss() {
    let cfg = Config::debug(256);
    let model = Model::new(cfg.clone(), &mut Rng::new(1));
    let mut rng = Rng::new(2);
    let ids: Vec<usize> = (0..2 * 16).map(|_| rng.gen_range(256)).collect();
    assert_eq!(model.forward(&ids, 2).shape(), &[2, 16, 256]);

    // до обучения модель почти равномерно «не знает» ничего: loss ≈ ln(V)
    let targets: Vec<usize> = (0..ids.len()).map(|_| rng.gen_range(256)).collect();
    let loss = model.loss(&ids, &targets, 2).item();
    let expected = (256f32).ln();
    assert!((loss - expected).abs() < 0.1, "initial loss {loss}, expected ≈ {expected}");
}

#[test]
fn mask_hides_the_future() {
    let m = causal_mask(3).to_vec();
    let inf = f32::NEG_INFINITY;
    assert_eq!(m, vec![0.0, inf, inf, 0.0, 0.0, inf, 0.0, 0.0, 0.0]);
}

#[test]
fn model_is_causal() {
    // замена токена на позиции 3 не должна менять логиты на позициях 0..3
    let model = Model::new(tiny(), &mut Rng::new(3));
    let v = model.cfg.vocab_size;
    let a = model.forward(&[1, 2, 3, 4, 5, 6], 1).to_vec();
    let b = model.forward(&[1, 2, 3, 9, 5, 6], 1).to_vec();
    assert_eq!(&a[..3 * v], &b[..3 * v], "past positions changed");
    assert_ne!(&a[3 * v..], &b[3 * v..], "the changed position must matter");
}

#[test]
fn batch_items_are_independent() {
    let model = Model::new(tiny(), &mut Rng::new(4));
    let single = model.forward(&[1, 2, 3, 4], 1).to_vec();
    let batched = model.forward(&[1, 2, 3, 4, 7, 7, 7, 7], 2).to_vec();
    for (x, y) in single.iter().zip(&batched[..single.len()]) {
        assert!((x - y).abs() < 1e-5);
    }
}

fn with_copy() -> Config {
    Config { copy_head: true, ..tiny() }
}

#[test]
fn whole_model_gradcheck() {
    check_gradients(tiny());
}

#[test]
fn whole_model_gradcheck_with_copy_head() {
    check_gradients(with_copy());
}

fn check_gradients(cfg: Config) {
    let model = Model::new(cfg, &mut Rng::new(5));
    // при стандартной инициализации 0.02 градиенты слишком малы для численных разностей во f32
    let mut rng = Rng::new(6);
    for p in model.parameters() {
        if p.ndim() >= 2 {
            p.set_data(Tensor::randn(p.shape(), 0.4, &mut rng).to_vec());
        }
    }
    let ids = [1, 4, 2, 8, 5, 7, 0, 3];
    let targets = [4, 2, 8, 5, 7, 0, 3, 10];
    let loss_fn = || model.loss(&ids, &targets, 2);

    let params = model.named_parameters();
    for (_, p) in &params {
        p.zero_grad();
    }
    loss_fn().backward();

    let eps = 1e-2f32;
    for (name, p) in &params {
        let analytic = p.grad().unwrap_or_else(|| panic!("{name}: no grad"));
        let base = p.to_vec();
        for i in 0..base.len() {
            let mut d = base.clone();
            d[i] = base[i] + eps;
            p.set_data(d.clone());
            let lp = loss_fn().item();
            d[i] = base[i] - eps;
            p.set_data(d);
            let lm = loss_fn().item();
            p.set_data(base.clone());
            let numeric = (lp - lm) / (2.0 * eps);
            let tol = 2e-2 * (1.0 + numeric.abs());
            assert!(
                (analytic[i] - numeric).abs() <= tol,
                "{name}[{i}]: analytic {} vs numeric {numeric}",
                analytic[i]
            );
        }
    }
}

#[test]
fn memorizes_a_sequence_and_generates_it() {
    let cfg = Config { d_model: 16, n_heads: 2, d_ff: 32, max_seq_len: 8, ..tiny() };
    let model = Model::new(cfg, &mut Rng::new(7));
    let seq = [3usize, 1, 4, 1, 5, 9, 2, 6, 5];
    let (ids, targets) = (&seq[..8], &seq[1..]);

    let cfg = AdamWConfig { lr: 1e-2, weight_decay: 0.0, ..AdamWConfig::default() };
    let mut opt = AdamW::new(model.parameters(), cfg);
    let mut loss = f32::MAX;
    for _ in 0..300 {
        let l = model.loss(ids, targets, 1);
        opt.zero_grad();
        l.backward();
        opt.step();
        loss = l.item();
    }
    assert!(loss < 0.05, "loss after training: {loss}");

    // жадная генерация с первого токена воспроизводит заученное
    let mut out = vec![seq[0]];
    while out.len() < seq.len() {
        let logits = model.next_token_logits(&out);
        let next = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
        out.push(next);
    }
    assert_eq!(out, seq);
}

#[test]
fn save_and_load_roundtrip() {
    roundtrip(tiny(), "roundtrip.tlm");
    roundtrip(with_copy(), "roundtrip-copy.tlm");
}

fn roundtrip(cfg: Config, file: &str) {
    let model = Model::new(cfg, &mut Rng::new(8));
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(file);
    model.save(&path).unwrap();
    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.cfg, model.cfg);
    assert_eq!(Model::read_config(&path).unwrap(), model.cfg);
    let ids = [1, 2, 3, 4];
    assert_eq!(loaded.forward(&ids, 1).to_vec(), model.forward(&ids, 1).to_vec());

    std::fs::write(&path, b"not a model").unwrap();
    assert!(Model::load(&path).is_err());
}

#[test]
fn save_and_load_quantized_roundtrip() {
    let cfg = tiny();
    let model = Model::new(cfg, &mut Rng::new(42));
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("roundtrip-q8.tlm");
    model.save_quantized(&path).unwrap();

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.cfg, model.cfg);
    assert_eq!(Model::read_config(&path).unwrap(), model.cfg);

    let ids = [1, 2, 3, 4];
    let orig = model.forward(&ids, 1).to_vec();
    let q8 = loaded.forward(&ids, 1).to_vec();
    for (a, b) in orig.iter().zip(q8.iter()) {
        assert!((a - b).abs() < 0.15, "expected ~{a}, got {b}");
    }
}

#[test]
fn save_and_load_quantized_q4_roundtrip() {
    let cfg = tiny();
    let model = Model::new(cfg, &mut Rng::new(42));
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("roundtrip-q4.tlm");
    model.save_quantized_q4(&path).unwrap();

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.cfg, model.cfg);
    assert_eq!(Model::read_config(&path).unwrap(), model.cfg);

    let ids = [1, 2, 3, 4];
    let orig = model.forward(&ids, 1).to_vec();
    let q4 = loaded.forward(&ids, 1).to_vec();
    for (a, b) in orig.iter().zip(q4.iter()) {
        assert!((a - b).abs() < 0.35, "expected ~{a}, got {b}");
    }
}

#[test]
fn save_and_load_quantized_q3_and_mixed_roundtrip() {
    let cfg = Config {
        vocab_size: 256,
        d_model: 256,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 4,
        d_ff: 256,
        max_seq_len: 16,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut Rng::new(42));

    // 1. Тест Q3_K
    let path_q3 = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("roundtrip-q3.tlm");
    model.save_quantized_q3(&path_q3).unwrap();
    let loaded_q3 = Model::load(&path_q3).unwrap();
    assert_eq!(loaded_q3.cfg, model.cfg);

    // Прямой стриминг Q3_K в QuantizedModel
    let qmodel_q3 = tl_model::QuantizedModel::load(&path_q3).unwrap();
    assert_eq!(qmodel_q3.cfg, model.cfg);

    let ids = [1, 2, 3, 4];
    let mut session = tl_model::QuantizedSession::new(&qmodel_q3);
    let logits = session.feed(&ids);
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(!logits.iter().any(|v| v.is_nan()));

    // 2. Тест Mixed-Precision
    let path_mixed = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("roundtrip-mixed.tlm");
    model.save_quantized_mixed(&path_mixed).unwrap();
    let loaded_mixed = Model::load(&path_mixed).unwrap();
    assert_eq!(loaded_mixed.cfg, model.cfg);

    let qmodel_mixed = tl_model::QuantizedModel::load(&path_mixed).unwrap();
    assert_eq!(qmodel_mixed.cfg, model.cfg);

    let mut session_m = tl_model::QuantizedSession::new(&qmodel_mixed);
    let logits_m = session_m.feed(&ids);
    assert_eq!(logits_m.len(), cfg.vocab_size);
    assert!(!logits_m.iter().any(|v| v.is_nan()));
}

#[test]
fn config_large_and_xl_sizes() {
    let large = Config::large(8192);
    let xl = Config::xl(8192);
    let xxl = Config::xxl(8192);

    large.validate();
    xl.validate();
    xxl.validate();

    let large_params = large.num_params();
    let xl_params = xl.num_params();
    let xxl_params = xxl.num_params();

    // large: ~486M
    assert!(large_params > 450_000_000 && large_params < 550_000_000, "large params: {large_params}");
    // xl: ~1.03B
    assert!(xl_params > 950_000_000 && xl_params < 1_100_000_000, "xl params: {xl_params}");
    // xxl: ~1.53B
    assert!(xxl_params > 1_450_000_000 && xxl_params < 1_650_000_000, "xxl params: {xxl_params}");
}

#[test]
fn kv_cache_matches_full_forward() {
    check_cache(tiny());
    check_cache(with_copy());
}

fn check_cache(cfg: Config) {
    let model = Model::new(cfg, &mut Rng::new(9));
    for p in model.parameters() {
        // крупнее стандартных весов, чтобы расхождение было заметно, если оно есть
        p.set_data(Tensor::randn(p.shape(), 0.3, &mut Rng::new(p.numel() as u64)).to_vec());
    }
    let ids = [3, 1, 4, 1, 5, 9];
    // кормим кусками разной длины: 3, затем 2, затем 1
    let mut cache = tl_model::KvCache::new(&model.cfg);
    let mut fed = 0;
    for chunk in [&ids[..3], &ids[3..5], &ids[5..]] {
        let cached = model.forward_cached(chunk, &mut cache);
        fed += chunk.len();
        let full = model.next_token_logits(&ids[..fed]);
        for (a, b) in cached.iter().zip(&full) {
            assert!((a - b).abs() < 1e-4, "after {fed} tokens: {a} vs {b}");
        }
    }
    assert_eq!(cache.len(), 6);
}

#[test]
fn session_survives_context_overflow() {
    let model = Model::new(tiny(), &mut Rng::new(10)); // max_seq_len = 6
    let mut s = tl_model::Session::new(&model);
    let mut logits = s.feed(&[1, 2, 3]);
    for t in 0..10 {
        logits = s.feed(&[t % 11]);
    }
    assert_eq!(s.tokens().len(), 13);
    // окно 6: кэш перестраивается по последним 3/4 окна (4 токена) на 7-м, 10-м и 13-м токене,
    // так что последние логиты — ровно свежий проход по последним 4 токенам
    let window = &s.tokens()[s.tokens().len() - 4..];
    let mut cache = tl_model::KvCache::new(&model.cfg);
    assert_eq!(logits, model.forward_cached(window, &mut cache));
}

#[test]
fn session_rollback_after_context_overflow_correctly_truncates_cache_and_clears_logits() {
    let model = Model::new(tiny(), &mut Rng::new(10)); // max_seq_len = 6
    let mut s = tl_model::Session::new(&model);

    // 1. Заполняем историю так, чтобы произошел overflow:
    for t in 0..10 {
        s.feed(&[t]);
    }
    assert_eq!(s.tokens().len(), 10);

    // 2. Симулируем спекулятивное декодирование: добавляем 2 драфт-токена
    s.feed(&[7, 8]);
    assert_eq!(s.tokens().len(), 12);

    // 3. Откат 2 отклонённых драфт-токенов:
    // rollback(10) должен откатить tokens до 10 и кэш до 4 (а не игнорировать из-за 10 > 6!)
    s.rollback(10);
    assert_eq!(s.tokens().len(), 10);
    assert_eq!(s.tokens(), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

    // 4. Проверяем, что следующий feed дает ровно тот же результат, что чистый проход без драфт-токенов
    let mut clean_session = tl_model::Session::new(&model);
    for t in 0..10 {
        clean_session.feed(&[t]);
    }
    let clean_logits = clean_session.feed(&[5]);
    let rolled_back_logits = s.feed(&[5]);

    assert_eq!(
        clean_logits, rolled_back_logits,
        "Rollback after context overflow must produce identical logits without draft residue!"
    );
}

#[test]
fn copy_head_is_added_to_a_trained_model() {
    let model = Model::new(tiny(), &mut Rng::new(11));
    let before = model.forward(&[1, 2, 3], 1).softmax().to_vec();
    let model = model.with_copy_head(&mut Rng::new(12));
    assert!(model.cfg.copy_head);
    assert_eq!(model.num_params(), model.cfg.num_params());
    // затвор почти закрыт: распределение почти то же, что без головы
    let after = model.forward(&[1, 2, 3], 1).softmax().to_vec();
    let max_diff = before.iter().zip(&after).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(max_diff < 0.15, "max diff {max_diff}");
}

#[test]
fn gqa_forward_and_cache_match_full_context() {
    // 4 query heads, 2 KV heads (2:1 GQA)
    let cfg = Config {
        n_heads: 4,
        n_kv_heads: 2,
        d_model: 16,
        d_ff: 24,
        qkv_bias: true,
        ..tiny()
    };
    let model = Model::new(cfg, &mut Rng::new(42));
    let ids = [2, 5, 1, 4, 3];
    let full = model.next_token_logits(&ids);
    let mut cache = tl_model::KvCache::new(&model.cfg);
    let cached = model.forward_cached(&ids, &mut cache);
    for (a, b) in cached.iter().zip(&full) {
        assert!((a - b).abs() < 1e-4, "cached {a} vs full {b}");
    }
}

#[test]
fn save_and_load_roundtrip_with_gqa_and_qkv_bias() {
    let cfg = Config {
        n_heads: 4,
        n_kv_heads: 2,
        d_model: 16,
        d_ff: 24,
        qkv_bias: true,
        ..tiny()
    };
    let model = Model::new(cfg, &mut Rng::new(99));
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("gqa_qkv.tlm");
    model.save(&path).unwrap();
    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.cfg, model.cfg);
    assert_eq!(loaded.cfg.n_kv_heads, 2);
    assert!(loaded.cfg.qkv_bias);
    let ids = [1, 3, 2];
    assert_eq!(model.forward(&ids, 1).to_vec(), loaded.forward(&ids, 1).to_vec());
}

#[test]
fn logit_soft_capping_bounds_values_and_matches_cache() {
    let cfg = Config {
        attn_logit_soft_cap: Some(5.0),
        final_logit_soft_cap: Some(3.0),
        ..tiny()
    };
    let model = Model::new(cfg, &mut Rng::new(77));
    let ids = [1, 3, 2, 4];
    let logits = model.forward(&ids, 1).to_vec();

    // Все выходные логиты строго ограничены [-3.0, +3.0]
    for &l in &logits {
        assert!(l.abs() <= 3.0, "logit {l} exceeds soft cap 3.0");
    }

    // Проверяем совпадение с KV-кэшем
    let full = model.next_token_logits(&ids);
    let mut cache = tl_model::KvCache::new(&model.cfg);
    let cached = model.forward_cached(&ids, &mut cache);
    for (a, b) in cached.iter().zip(&full) {
        assert!((a - b).abs() < 1e-4, "cached {a} vs full {b}");
    }
}

#[test]
fn save_and_load_roundtrip_with_yarn_rope_scaling() {
    let cfg = Config {
        rope_scaling: Some(tl_model::RopeScaling::yarn(4.0, 16)),
        ..tiny()
    };
    let model = Model::new(cfg, &mut Rng::new(88));
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("yarn_rope.tlm");
    model.save(&path).unwrap();
    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.cfg, model.cfg);
    assert!(matches!(loaded.cfg.rope_scaling, Some(tl_model::RopeScaling::Yarn { factor, .. }) if (factor - 4.0).abs() < 1e-5));

    let ids = [1, 4, 3, 2];
    let full = loaded.next_token_logits(&ids);
    let mut cache = tl_model::KvCache::new(&loaded.cfg);
    let cached = loaded.forward_cached(&ids, &mut cache);
    for (a, b) in cached.iter().zip(&full) {
        assert!((a - b).abs() < 1e-4, "cached {a} vs full {b}");
    }
}

#[test]
fn n_kv_heads_zero_and_exceeding_defaults_to_mha() {
    for bad_kv in [0, 999] {
        let mut cfg = tiny();
        cfg.n_kv_heads = bad_kv;
        assert_eq!(cfg.actual_n_kv_heads(), cfg.n_heads);
        cfg.validate();

        // Проверяем создание кэшей напрямую по cfg
        let mut cache = tl_model::KvCache::new(&cfg);
        let paged_cache = tl_model::paged::PagedKvCache::new(&cfg, 4);
        assert_eq!(paged_cache.layers.len(), cfg.n_layers);

        let model = Model::new(cfg, &mut Rng::new(99));
        assert_eq!(model.cfg.n_kv_heads, model.cfg.n_heads);

        let ids = [1, 2, 3];
        let logits = model.forward(&ids, 1);
        assert_eq!(logits.shape(), &[1, 3, model.cfg.vocab_size]);
        let cached_logits = model.forward_cached(&ids, &mut cache);
        assert_eq!(cached_logits.len(), model.cfg.vocab_size);
    }
}

#[test]
fn copy_cache_evicts_streaming_in_sync_with_kv_cache() {
    let mut cfg = tiny();
    cfg.copy_head = true;
    cfg.max_seq_len = 64;
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let mut cache = tl_model::KvCache::new(&cfg);

    // Добавляем 20 токенов по одному
    for i in 0..20 {
        let tok = (i % (cfg.vocab_size - 1)) + 1;
        let logits = model.forward_cached(&[tok], &mut cache);
        assert_eq!(logits.len(), cfg.vocab_size);
    }

    assert_eq!(cache.len(), 20);
    assert_eq!(cache.copy_cache().len(), 20);

    // Применяем StreamingLLM: сохраняем 2 sink-токена и 6 window-токенов
    let sink_tokens = 2;
    let window_tokens = 6;
    cache.evict_streaming(sink_tokens, window_tokens);

    // Проверяем, что кэш слоев и CopyCache синхронно сократились до 8 токенов
    assert_eq!(cache.len(), 8);
    assert_eq!(cache.copy_cache().len(), 8);

    // Продолжаем генерацию после вытеснения
    for i in 0..5 {
        let tok = (i % (cfg.vocab_size - 1)) + 1;
        let logits = model.forward_cached(&[tok], &mut cache);
        assert_eq!(logits.len(), cfg.vocab_size);
        // Проверяем, что логиты являются валидными числами (без NaN/Inf)
        for &l in &logits {
            assert!(!l.is_nan() && !l.is_infinite());
        }
    }

    assert_eq!(cache.len(), 13);
    assert_eq!(cache.copy_cache().len(), 13);
}

#[test]
fn truncate_after_streaming_eviction_preserves_absolute_position() {
    let mut cfg = tiny();
    cfg.max_seq_len = 64;
    let model = Model::new(cfg.clone(), &mut Rng::new(42));
    let mut cache = tl_model::KvCache::new(&cfg);

    // 1. Добавляем 20 токенов
    for i in 0..20 {
        let tok = (i % (cfg.vocab_size - 1)) + 1;
        model.forward_cached(&[tok], &mut cache);
    }
    assert_eq!(cache.len(), 20);
    assert_eq!(cache.absolute_position(), 20);

    // 2. Вытесняем промежуточные токены: оставляем 2 sink и 6 window токенов (итого 8)
    cache.evict_streaming(2, 6);
    assert_eq!(cache.len(), 8);
    // Абсолютная позиция остаётся равной 20
    assert_eq!(cache.absolute_position(), 20);

    // 3. Спекулятивно добавляем 4 кандидата
    for i in 0..4 {
        let tok = ((i + 7) % (cfg.vocab_size - 1)) + 1;
        model.forward_cached(&[tok], &mut cache);
    }
    assert_eq!(cache.len(), 12);
    assert_eq!(cache.absolute_position(), 24);

    // 4. Откатываем 2 отклонённых токена через truncate: оставляем 10 токенов
    cache.truncate(10, cfg.head_dim());
    assert_eq!(cache.len(), 10);
    // КРИТИЧНО: абсолютная позиция должна стать 24 - 2 = 22, а НЕ 10!
    assert_eq!(
        cache.absolute_position(),
        22,
        "truncate must decrease absolute_position by the number of truncated tokens, not reset to new_len"
    );

    // 5. Следующий токен должен получить абсолютную позицию 22
    let next_tok = 5;
    model.forward_cached(&[next_tok], &mut cache);
    assert_eq!(cache.len(), 11);
    assert_eq!(cache.absolute_position(), 23);
}

#[test]
fn chunked_loss_matches_full_loss_and_gradients() {
    let cfg = Config {
        max_seq_len: 64,
        ..tiny()
    };
    let model1 = Model::new(cfg.clone(), &mut Rng::new(42));
    let model2 = Model::new(cfg, &mut Rng::new(42)); // identical weights

    // Batch = 2, Seq = 16 (total 32 tokens)
    let ids: Vec<usize> = (0..32).map(|i| (i % 9) + 1).collect();
    let mut targets: Vec<usize> = (0..32).map(|i| ((i + 1) % 9) + 1).collect();
    // Insert some IGNORE tokens to test masked elements
    targets[3] = tl_tensor::IGNORE;
    targets[18] = tl_tensor::IGNORE;

    // Direct unchunked loss
    let loss_full = {
        let logits = model1.forward(&ids, 2);
        logits.reshape(&[ids.len(), model1.cfg.vocab_size]).cross_entropy(&targets)
    };
    loss_full.backward();

    // Chunked loss with small chunk size 6 to force multiple uneven chunks
    let loss_chunked = model2.chunked_loss(&ids, &targets, 2, 6);
    loss_chunked.backward();

    let diff_val = (loss_full.item() - loss_chunked.item()).abs();
    assert!(
        diff_val < 1e-4,
        "Loss value mismatch: full {} vs chunked {}",
        loss_full.item(),
        loss_chunked.item()
    );

    // Verify all parameter gradients match
    for (p1, p2) in model1.parameters().iter().zip(model2.parameters()) {
        let g1 = p1.grad().expect("p1 grad");
        let g2 = p2.grad().expect("p2 grad");
        assert_eq!(g1.len(), g2.len());
        for (idx, (&v1, &v2)) in g1.iter().zip(&g2).enumerate() {
            assert!(
                (v1 - v2).abs() < 1e-4,
                "Gradient mismatch at index {idx}: full {v1} vs chunked {v2}"
            );
        }
    }
}


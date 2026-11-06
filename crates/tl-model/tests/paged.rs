use tl_model::{paged_attention_decode_step, BlockPool, Config, Model, PagedLayerCache, PagedSession};
use tl_tensor::Rng;

#[test]
fn block_pool_alloc_and_reuse() {
    let mut pool = BlockPool::new(4, 16, 2, 8);
    assert_eq!(pool.num_free(), 4);
    assert_eq!(pool.total_blocks(), 4);

    let b1 = pool.alloc_block();
    let _b2 = pool.alloc_block();
    assert_eq!(pool.num_free(), 2);

    pool.free_block(b1);
    assert_eq!(pool.num_free(), 3);

    // Повторное выделение забирает освобождённый блок
    let b3 = pool.alloc_block();
    assert_eq!(b3, b1);
}

#[test]
fn paged_layer_cache_grows_and_releases() {
    let mut pool = BlockPool::new(10, 4, 2, 8); // block_size = 4
    let mut cache = PagedLayerCache::new(2, 8, 4);

    let k_tok = vec![1.0f32; 16]; // 2 головы * 8 dim
    let v_tok = vec![2.0f32; 16];

    // Добавляем 9 токенов -> должно занять ceil(9 / 4) = 3 блока
    for _ in 0..9 {
        cache.append_token(&mut pool, &k_tok, &v_tok);
    }

    assert_eq!(cache.len, 9);
    assert_eq!(cache.block_table.len(), 3);
    assert_eq!(pool.num_free(), 7);

    // Освобождение возвращает все 3 блока в пул
    cache.release(&mut pool);
    assert_eq!(cache.len, 0);
    assert_eq!(cache.block_table.len(), 0);
    assert_eq!(pool.num_free(), 10);
}

#[test]
fn paged_attention_decode_matches_standard_attention_calculation() {
    let block_size = 4;
    let n_heads = 4;
    let n_kv_heads = 2; // GQA 2:1
    let head_dim = 8;
    let mut pool = BlockPool::new(8, block_size, n_kv_heads, head_dim);
    let mut cache = PagedLayerCache::new(n_kv_heads, head_dim, block_size);

    let mut rng = Rng::new(42);

    // Генерируем 7 токенов K и V
    let num_tokens = 7;
    let mut all_k = Vec::new();
    let mut all_v = Vec::new();

    for _ in 0..num_tokens {
        let k: Vec<f32> = (0..n_kv_heads * head_dim).map(|_| rng.normal()).collect();
        let v: Vec<f32> = (0..n_kv_heads * head_dim).map(|_| rng.normal()).collect();
        cache.append_token(&mut pool, &k, &v);
        all_k.push(k);
        all_v.push(v);
    }

    // Вектор запроса q [n_heads, head_dim]
    let q: Vec<f32> = (0..n_heads * head_dim).map(|_| rng.normal()).collect();

    let mut paged_out = vec![0.0f32; n_heads * head_dim];
    paged_attention_decode_step(
        &q,
        &cache,
        &pool,
        n_heads,
        n_kv_heads,
        head_dim,
        Some(10.0), // с soft-capping
        &mut paged_out,
    );

    // Эталонный расчет внимания
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa_ratio = n_heads / n_kv_heads;

    let mut ref_out = vec![0.0f32; n_heads * head_dim];

    for h_q in 0..n_heads {
        let h_kv = h_q / gqa_ratio;
        let q_head = &q[h_q * head_dim..(h_q + 1) * head_dim];

        let mut scores = Vec::new();
        for k_t in all_k.iter().take(num_tokens).map(|k| &k[h_kv * head_dim..(h_kv + 1) * head_dim]) {
            let dot: f32 = q_head.iter().zip(k_t).map(|(a, b)| a * b).sum();
            let mut s = dot * scale;
            s = 10.0 * (s / 10.0).tanh(); // soft cap
            scores.push(s);
        }

        let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_exp: f32 = exps.iter().sum();

        let out_head = &mut ref_out[h_q * head_dim..(h_q + 1) * head_dim];
        for (t, &exp) in exps.iter().enumerate() {
            let weight = exp / sum_exp;
            let v_t = &all_v[t][h_kv * head_dim..(h_kv + 1) * head_dim];
            for d in 0..head_dim {
                out_head[d] += weight * v_t[d];
            }
        }
    }

    for (i, (got, want)) in paged_out.iter().zip(&ref_out).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "mismatch at {i}: got {got}, want {want}"
        );
    }
}

#[test]
fn paged_session_matches_standard_model_forward_cached() {
    let mut rng = tl_tensor::Rng::new(42);
    let cfg = Config {
        vocab_size: 32,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: Some(15.0),
        final_logit_soft_cap: Some(15.0),
        qkv_bias: false,
        copy_head: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut rng);
    let prompt = vec![3, 7, 12, 19, 25];

    // 1. Стандартный KvCache и forward_cached
    let mut standard_cache = tl_model::KvCache::new(&cfg);
    let mut standard_logits = Vec::new();
    for &tok in &prompt {
        standard_logits = model.forward_cached(&[tok], &mut standard_cache);
    }

    // 2. PagedSession и forward_paged_step
    let mut pool = BlockPool::new(16, 4, cfg.n_kv_heads, cfg.head_dim());
    let mut paged_session = PagedSession::new(&model, 4);
    let paged_logits = paged_session.prefill(&mut pool, &prompt);

    assert_eq!(paged_session.tokens, prompt);
    assert_eq!(paged_logits.len(), standard_logits.len());
    for (i, (&p, &s)) in paged_logits.iter().zip(&standard_logits).enumerate() {
        assert!((p - s).abs() < 1e-4, "mismatch at logit {i}: paged {p} vs standard {s}");
    }

    // 3. Шаг декодирования следующего токена
    let next_tok = 15;
    let next_std = model.forward_cached(&[next_tok], &mut standard_cache);
    let next_paged = paged_session.step(&mut pool, next_tok);

    for (i, (&p, &s)) in next_paged.iter().zip(&next_std).enumerate() {
        assert!((p - s).abs() < 1e-4, "next token mismatch at logit {i}: paged {p} vs standard {s}");
    }

    // 4. Освобождение страниц обратно в пул
    let initial_free = pool.num_free();
    paged_session.release(&mut pool);
    assert!(pool.num_free() >= initial_free);
}

#[test]
fn streaming_llm_attention_sinks_eviction() {
    let mut pool = BlockPool::new(16, 4, 2, 8);
    let mut layer = PagedLayerCache::new(2, 8, 4);

    let k = vec![1.0; 2 * 8];
    let v = vec![1.0; 2 * 8];

    // Добавляем 20 токенов (5 блоков по 4 токена)
    for _ in 0..20 {
        layer.append_token(&mut pool, &k, &v);
    }
    assert_eq!(layer.block_table.len(), 5);
    assert_eq!(layer.len, 20);
    assert_eq!(pool.num_free(), 16 - 5);

    let initial_sink = layer.block_table[0];
    let recent_b3 = layer.block_table[3];
    let recent_b4 = layer.block_table[4];

    // Применяем StreamingLLM: сохраняем 1 блок-якорь и 2 последних блока (итого 3 блока, 2 средних блока вытесняются)
    layer.evict_streaming(&mut pool, 1, 2);

    assert_eq!(layer.block_table.len(), 3);
    assert_eq!(layer.block_table[0], initial_sink);
    assert_eq!(layer.block_table[1], recent_b3);
    assert_eq!(layer.block_table[2], recent_b4);
    assert_eq!(layer.len, 12); // 3 * 4 токена
    assert_eq!(pool.num_free(), 16 - 3); // 2 блока вернулись в пул!
    // Абсолютная позиция RoPE не уменьшается при вытеснении кэша
    assert_eq!(layer.absolute_position, 20);

    // Следующий токен получает строго следующую абсолютную позицию
    layer.append_token(&mut pool, &k, &v);
    assert_eq!(layer.len, 13);
    assert_eq!(layer.absolute_position, 21);
}

#[test]
fn paged_session_streaming_bounds_tokens_and_preserves_absolute_position() {
    let mut rng = tl_tensor::Rng::new(12345);
    let cfg = Config {
        vocab_size: 32,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 128,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        qkv_bias: false,
        copy_head: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut rng);
    let block_size = 4;
    let sink_blocks = 1;
    let window_blocks = 2;
    let max_tokens = 16;

    let mut pool = BlockPool::new(32, block_size, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut session = PagedSession::new(&model, block_size);

    // Префилл: 4 токена
    let prompt = vec![1, 2, 3, 4];
    session.prefill(&mut pool, &prompt);
    assert_eq!(session.tokens.len(), 4);
    assert_eq!(session.absolute_position(), 4);

    // Генерируем 60 токенов через step_streaming
    for step_i in 0..60 {
        let next_tok = (step_i % 30) + 1;
        session.step_streaming(&mut pool, next_tok, max_tokens, sink_blocks, window_blocks);
    }

    // Всего обработано 4 + 60 = 64 токена
    assert_eq!(session.absolute_position(), 64);
    assert_eq!(session.cache.absolute_position(), 64);

    // Память tokens ограничена O(1): сохраняются только sink_blocks + window_blocks + текущий блок
    let max_expected_tokens = (sink_blocks + window_blocks + 1) * block_size;
    assert!(
        session.tokens.len() <= max_expected_tokens,
        "tokens vector grew unbounded: len={}, expected at most {}",
        session.tokens.len(),
        max_expected_tokens
    );
    assert!(session.cache.len() <= max_expected_tokens);
}

#[test]
fn paged_attention_matches_standard_model_across_streaming_eviction_cycles() {
    let mut rng = tl_tensor::Rng::new(999);
    let cfg = Config {
        vocab_size: 32,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 128,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: Some(15.0),
        final_logit_soft_cap: Some(15.0),
        qkv_bias: false,
        copy_head: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut rng);
    let block_size = 4;
    let sink_blocks = 1; // 4 токена
    let window_blocks = 2; // 8 токенов
    let max_blocks = sink_blocks + window_blocks; // 3 блока = 12 токенов
    let evict_threshold = (max_blocks + 1) * block_size; // 16 токенов

    let mut pool = BlockPool::new(32, block_size, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut paged_session = PagedSession::new(&model, block_size);
    let mut std_cache = tl_model::KvCache::new(&cfg);

    // Префилл: 4 токена (ровно 1 блок)
    let prompt = vec![3, 7, 12, 19];
    let mut std_logits = Vec::new();
    for &tok in &prompt {
        std_logits = model.forward_cached(&[tok], &mut std_cache);
    }
    let paged_logits = paged_session.prefill(&mut pool, &prompt);

    for (i, (&p, &s)) in paged_logits.iter().zip(&std_logits).enumerate() {
        assert!((p - s).abs() < 1e-4, "prefill mismatch at logit {i}: {p} vs {s}");
    }

    // Генерируем 40 токенов (10 полных циклов вытеснения блоков)
    for step_i in 0..40 {
        let tok = (step_i * 7 + 11) % (cfg.vocab_size - 1) + 1;

        // 1. Вытеснение в стандартной модели, синхронное с PagedAttention
        if std_cache.len() >= evict_threshold {
            std_cache.evict_streaming(sink_blocks * block_size, window_blocks * block_size);
        }
        let std_out = model.forward_cached(&[tok], &mut std_cache);

        // 2. Шаг в PagedSession с вытеснением
        let paged_out = paged_session.step_streaming(
            &mut pool,
            tok,
            evict_threshold,
            sink_blocks,
            window_blocks,
        );

        // 3. Проверяем строгое совпадение длины и абсолютной позиции
        assert_eq!(
            std_cache.len(),
            paged_session.cache.len(),
            "cache len mismatch at step {step_i}"
        );
        assert_eq!(
            std_cache.absolute_position(),
            paged_session.absolute_position(),
            "absolute position mismatch at step {step_i}"
        );

        // 4. Проверяем полную математическую эквивалентность логитов после вытеснения
        for (idx, (&p, &s)) in paged_out.iter().zip(&std_out).enumerate() {
            assert!(
                (p - s).abs() < 1e-4,
                "eviction cycle mismatch at step {step_i}, logit {idx}: paged {p} vs std {s}"
            );
        }
    }
}

#[test]
fn paged_truncate_after_streaming_eviction_preserves_absolute_position() {
    let mut pool = BlockPool::new(16, 4, 2, 8);
    let mut layer = PagedLayerCache::new(2, 8, 4);

    let k = vec![1.0; 2 * 8];
    let v = vec![1.0; 2 * 8];

    // 1. Добавляем 20 токенов (5 блоков по 4 токена)
    for _ in 0..20 {
        layer.append_token(&mut pool, &k, &v);
    }
    assert_eq!(layer.len, 20);
    assert_eq!(layer.absolute_position, 20);
    assert_eq!(layer.block_table.len(), 5);

    // 2. Вытесняем 2 средних блока: оставляем 1 sink (блок 0) и 2 window (блоки 3, 4)
    layer.evict_streaming(&mut pool, 1, 2);
    assert_eq!(layer.len, 12);
    assert_eq!(layer.absolute_position, 20);
    assert_eq!(layer.block_table.len(), 3);

    // 3. Добавляем 3 спекулятивных токена
    for _ in 0..3 {
        layer.append_token(&mut pool, &k, &v);
    }
    assert_eq!(layer.len, 15);
    assert_eq!(layer.absolute_position, 23);
    assert_eq!(layer.block_table.len(), 4);

    // 4. Откатываем 2 токена (new_len = 13)
    layer.truncate(&mut pool, 13);
    assert_eq!(layer.len, 13);
    // КРИТИЧНО: absolute_position уменьшается только на 2 (23 - 2 = 21), а не сбрасывается в 13!
    assert_eq!(layer.absolute_position, 21);
    // 13 токенов при block_size=4 требуют 4 блока (ceil(13/4) = 4)
    assert_eq!(layer.block_table.len(), 4);

    // 5. Откатываем до 12 токенов (ровно 3 блока)
    layer.truncate(&mut pool, 12);
    assert_eq!(layer.len, 12);
    assert_eq!(layer.absolute_position, 20);
    assert_eq!(layer.block_table.len(), 3); // 4-й блок освобождён обратно в пул!
}

#[test]
fn paged_session_truncate_clears_last_logits_and_syncs_lengths() {
    let mut rng = tl_tensor::Rng::new(55);
    let cfg = Config {
        vocab_size: 16,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        qkv_bias: false,
        copy_head: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut rng);
    let block_size = 4;
    let mut pool = BlockPool::new(16, block_size, 2, 8);
    let mut session = PagedSession::new(&model, block_size);

    // 1. Префилл 4 токена
    let prompt = vec![1, 2, 3, 4];
    session.prefill(&mut pool, &prompt);
    assert!(session.last_logits.is_some(), "prefill should populate last_logits");
    assert_eq!(session.tokens.len(), 4);
    assert_eq!(session.cache.len(), 4);

    // 2. Откатываем до 2 токенов
    session.truncate(&mut pool, 2);
    assert!(session.last_logits.is_none(), "truncate must clear last_logits to prevent stale logits sampling");
    assert_eq!(session.tokens.len(), 2);
    assert_eq!(session.cache.len(), 2);
    assert_eq!(session.tokens, vec![1, 2]);

    // 3. Следующий шаг после отката заполняет last_logits заново
    let logits = session.step(&mut pool, 5);
    assert!(session.last_logits.is_some());
    assert_eq!(session.tokens, vec![1, 2, 5]);
    assert_eq!(session.cache.len(), 3);
    assert_eq!(session.last_logits.as_ref().unwrap().len(), logits.len());
}

#[test]
fn rollback_after_streaming_llm_preserves_absolute_position_and_returns_blocks() {
    let mut rng = tl_tensor::Rng::new(77);
    let cfg = Config {
        vocab_size: 16,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        qkv_bias: false,
        copy_head: false,
        rope_scaling: None,
    };
    let model = Model::new(cfg, &mut rng);
    let block_size = 4;
    let sink_blocks = 1;
    let window_blocks = 2;
    let max_tokens = 16;

    let mut pool = BlockPool::new(32, block_size, 2, 8);
    let initial_free = pool.num_free();
    let mut session = PagedSession::new(&model, block_size);

    // 1. Прогоняем 24 токена через streaming и сжимаем до целевого окна
    for i in 0..24 {
        let tok = (i % 14) + 1;
        session.step_streaming(&mut pool, tok, max_tokens, sink_blocks, window_blocks);
    }
    session.evict_streaming(&mut pool, sink_blocks, window_blocks);
    assert_eq!(session.cache.len(), 12);
    assert_eq!(session.tokens.len(), 12);
    assert_eq!(session.absolute_position(), 24);
    // Для 2 слоев выделено 3 блока на слой = 6 блоков суммарно
    assert_eq!(pool.num_free(), initial_free - 6);

    // 2. Спекулятивно добавляем 3 токена через обычный step (занимает 4-й блок в каждом слое)
    for i in 0..3 {
        session.step(&mut pool, i + 1);
    }
    assert_eq!(session.cache.len(), 15);
    assert_eq!(session.tokens.len(), 15);
    assert_eq!(session.absolute_position(), 27);
    // 4 блока на слой = 8 блоков суммарно
    assert_eq!(pool.num_free(), initial_free - 8);

    // 3. Откатываем обратно до 12 токенов
    session.truncate(&mut pool, 12);
    assert_eq!(session.cache.len(), 12);
    assert_eq!(session.tokens.len(), 12);
    // КРИТИЧНО: абсолютная позиция уменьшилась ровно на 3 (27 - 3 = 24), а не сбросилась в 12!
    assert_eq!(session.absolute_position(), 24);
    // Лишние хвостовые блоки возвращены в пул (снова 6 блоков свободно)
    assert_eq!(pool.num_free(), initial_free - 6);
    assert!(session.last_logits.is_none());
}

#[test]
fn copy_head_matches_between_standard_and_paged_attention() {
    let mut rng = tl_tensor::Rng::new(101);
    let cfg = Config {
        vocab_size: 16,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        qkv_bias: false,
        copy_head: true, // Включаем копирующую голову!
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut rng);
    let block_size = 4;

    let mut pool = BlockPool::new(16, block_size, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut paged_session = PagedSession::new(&model, block_size);
    let mut std_cache = tl_model::KvCache::new(&cfg);

    let prompt = vec![2, 5, 8, 11];

    // 1. Префилл через стандартный forward_cached
    let mut std_logits = Vec::new();
    for &tok in &prompt {
        std_logits = model.forward_cached(&[tok], &mut std_cache);
    }

    // 2. Префилл через PagedSession
    let paged_logits = paged_session.prefill(&mut pool, &prompt);

    // 3. Проверяем полное совпадение логитов с учётом CopyHead
    assert_eq!(paged_logits.len(), std_logits.len());
    for (i, (&p, &s)) in paged_logits.iter().zip(&std_logits).enumerate() {
        assert!(
            (p - s).abs() < 1e-4,
            "copy_head mismatch at prefill logit {i}: paged {p} vs std {s}"
        );
    }
    assert_eq!(paged_session.cache.copy.len(), std_cache.copy_cache().len());

    // 4. Декодирование следующего токена (с возможностью копирования токена 2)
    let next_tok = 2;
    let std_next = model.forward_cached(&[next_tok], &mut std_cache);
    let paged_next = paged_session.step(&mut pool, next_tok);

    for (i, (&p, &s)) in paged_next.iter().zip(&std_next).enumerate() {
        assert!(
            (p - s).abs() < 1e-4,
            "copy_head mismatch at step logit {i}: paged {p} vs std {s}"
        );
    }
    assert_eq!(paged_session.cache.copy.len(), std_cache.copy_cache().len());
}

#[test]
fn copy_head_streaming_eviction_sync_on_incomplete_blocks() {
    let mut rng = tl_tensor::Rng::new(202);
    let cfg = Config {
        vocab_size: 16,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        qkv_bias: false,
        copy_head: true,
        rope_scaling: None,
    };
    let model = Model::new(cfg.clone(), &mut rng);
    let block_size = 4;
    let sink_blocks = 1;
    let window_blocks = 2;

    let mut pool = BlockPool::new(16, block_size, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut session = PagedSession::new(&model, block_size);

    // Добавляем ровно 17 токенов (5 блоков: 4 полных по 4 токена, 1 неполный с 1 токеном)
    let tokens: Vec<usize> = (0..17).map(|i| (i % 14) + 1).collect();
    session.prefill(&mut pool, &tokens);

    assert_eq!(session.cache.len(), 17);
    assert_eq!(session.tokens.len(), 17);
    assert_eq!(session.cache.copy.len(), 17);
    assert_eq!(session.cache.layers[0].block_table.len(), 5);

    // Вытесняем средние блоки:
    // Из 5 блоков вытесняются blocks 1 и 2 (8 токенов).
    // Должно остаться: block 0 (4 токена) + blocks 3, 4 (5 токенов) = 9 токенов!
    session.evict_streaming(&mut pool, sink_blocks, window_blocks);

    assert_eq!(session.cache.len(), 9, "PagedKvCache must have 9 tokens");
    assert_eq!(session.tokens.len(), 9, "session.tokens must have 9 tokens");
    assert_eq!(
        session.cache.copy.len(),
        9,
        "CopyCache must have exactly 9 tokens in sync with PagedKvCache on incomplete trailing blocks!"
    );
    assert_eq!(
        session.cache.copy.ids(),
        session.tokens.as_slice(),
        "CopyCache.ids must exactly match session.tokens"
    );

    // Делаем шаг декодирования следующего токена после вытеснения
    let logits = session.step(&mut pool, 3);
    assert_eq!(session.cache.len(), 10);
    assert_eq!(session.tokens.len(), 10);
    assert_eq!(session.cache.copy.len(), 10);
    assert_eq!(logits.len(), cfg.vocab_size);
    for &l in &logits {
        assert!(!l.is_nan() && !l.is_infinite());
    }
}

#[test]
fn rope_scaling_linear_and_yarn_equivalence_between_standard_and_paged() {
    let mut rng = Rng::new(123);
    let mut cfg = Config {
        vocab_size: 50,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 64,
        norm_eps: 1e-5,
        rope_base: 10000.0,
        attn_logit_soft_cap: Some(15.0),
        final_logit_soft_cap: Some(15.0),
        qkv_bias: false,
        copy_head: false,
        rope_scaling: Some(tl_model::RopeScaling::linear(2.0)),
    };
    let model = Model::new(cfg.clone(), &mut rng);

    let tokens = [3, 7, 12, 18, 25];

    // 1. Стандартный forward_cached
    let mut std_cache = tl_model::KvCache::new(&cfg);
    let mut std_logits = Vec::new();
    for &tok in &tokens {
        std_logits = model.forward_cached(&[tok], &mut std_cache);
    }

    // 2. Paged forward_paged_step (использует LUT для pos < 2048)
    let mut pool = BlockPool::new(100, 4, cfg.actual_n_kv_heads(), cfg.head_dim());
    let mut paged_cache = tl_model::PagedKvCache::new(&cfg, 4);
    let mut paged_logits = Vec::new();
    for &tok in &tokens {
        paged_logits = model.forward_paged_step(tok, &mut paged_cache, &mut pool);
    }

    assert_eq!(std_logits.len(), paged_logits.len());
    for (i, (&a, &b)) in std_logits.iter().zip(&paged_logits).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "Linear RoPE scaling mismatch at logit {i}: standard {a} vs paged {b}"
        );
    }

    // 3. YaRN scaling через set_rope_scaling
    cfg.rope_scaling = None;
    let mut model_yarn = Model::new(cfg.clone(), &mut Rng::new(456));
    model_yarn.set_rope_scaling(Some(tl_model::RopeScaling::yarn(4.0, 16)));
    let yarn_cfg = model_yarn.cfg.clone();

    let mut std_cache_y = tl_model::KvCache::new(&yarn_cfg);
    let mut std_logits_y = Vec::new();
    for &tok in &tokens {
        std_logits_y = model_yarn.forward_cached(&[tok], &mut std_cache_y);
    }

    let mut pool_y = BlockPool::new(100, 4, yarn_cfg.actual_n_kv_heads(), yarn_cfg.head_dim());
    let mut paged_cache_y = tl_model::PagedKvCache::new(&yarn_cfg, 4);
    let mut paged_logits_y = Vec::new();
    for &tok in &tokens {
        paged_logits_y = model_yarn.forward_paged_step(tok, &mut paged_cache_y, &mut pool_y);
    }

    assert_eq!(std_logits_y.len(), paged_logits_y.len());
    for (i, (&a, &b)) in std_logits_y.iter().zip(&paged_logits_y).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "YaRN RoPE scaling mismatch at logit {i}: standard {a} vs paged {b}"
        );
    }
}

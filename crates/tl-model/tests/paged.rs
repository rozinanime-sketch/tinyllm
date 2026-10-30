use tl_model::{paged_attention_decode_step, BlockPool, PagedLayerCache};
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

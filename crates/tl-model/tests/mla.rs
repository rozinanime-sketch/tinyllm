use tl_model::{MlaAttention, MlaCache, MlaConfig};
use tl_nn::{Module, Rope};
use tl_tensor::{Rng, Tensor};

#[test]
fn test_mla_forward_shape_and_autograd() {
    let (b, t, d) = (2, 8, 32);
    let (h, dh) = (4, 8);
    let mut rng = Rng::new(42);

    let mut cfg = MlaConfig::new(d, h, dh);
    cfg.kv_lora_rank = 16;
    cfg.qk_rope_head_dim = 4;
    cfg.soft_cap = Some(15.0); // Gemma 2 style logit soft-capping

    let mla = MlaAttention::new(cfg, 0.02, &mut rng);
    let rope = Rope::new(4, 10000.0);

    let x = Tensor::randn(&[b, t, d], 1.0, &mut rng).into_param();
    let out = mla.forward(&x, &rope);

    assert_eq!(out.shape(), &[b, t, d]);

    // Проверяем обратный проход autograd через все низкоранговые матрицы
    let loss = out.sum();
    loss.backward();

    assert!(x.grad().is_some(), "Input x must receive gradients");
    for param in mla.parameters() {
        assert!(param.grad().is_some(), "MLA parameter must receive gradients");
    }
}

#[test]
fn test_mla_memory_compression_ratio() {
    let _d_model = 512;
    let n_heads = 16;
    let head_dim = 64;
    let kv_lora_rank = 128;
    let qk_rope_head_dim = 32;

    let mla_cache = MlaCache::new(kv_lora_rank, qk_rope_head_dim);

    // Стандартный MHA кэш на 1 токен: 2 * n_heads * head_dim = 2 * 16 * 64 = 2048 f32 (8192 байта)
    let standard_mha_floats_per_token = 2 * n_heads * head_dim;

    // MLA кэш на 1 токен: d_c + d_R = 128 + 32 = 160 f32 (640 байт)
    let mla_floats_per_token = mla_cache.d_c + mla_cache.d_r;

    let compression_ratio = standard_mha_floats_per_token as f32 / mla_floats_per_token as f32;
    assert!(
        compression_ratio > 10.0,
        "MLA must provide >10x memory compression (got {compression_ratio:.2}x)"
    );
}

#[test]
fn test_mla_cached_generation_matches_forward() {
    let d = 16;
    let (h, dh) = (2, 8);
    let mut rng = Rng::new(99);

    let mut cfg = MlaConfig::new(d, h, dh);
    cfg.kv_lora_rank = 8;
    cfg.qk_rope_head_dim = 4;
    cfg.soft_cap = Some(10.0);

    let mla = MlaAttention::new(cfg, 0.02, &mut rng);
    let rope = Rope::new(4, 10000.0);

    let mut cache = MlaCache::new(8, 4);

    let tokens = [
        Tensor::randn(&[1, 1, d], 0.5, &mut rng),
        Tensor::randn(&[1, 1, d], 0.5, &mut rng),
        Tensor::randn(&[1, 1, d], 0.5, &mut rng),
    ];

    let mut full_vec = Vec::new();
    let mut cached_outputs = Vec::new();

    for t in &tokens {
        full_vec.extend_from_slice(&t.data());
        let out_step = mla.forward_cached(t, &rope, &mut cache);
        assert_eq!(out_step.shape(), &[1, 1, d]);
        cached_outputs.push(out_step);
    }

    assert_eq!(cache.len(), 3);

    // Сравниваем с полным forward проходом
    let full_x = Tensor::from_vec(full_vec, &[1, 3, d]);
    let full_out = mla.forward(&full_x, &rope);
    let full_data = full_out.data();

    for (step, cached_out) in cached_outputs.iter().enumerate() {
        let cached_data = cached_out.data();
        let expected = &full_data[step * d..(step + 1) * d];
        for (i, (&actual, &exp)) in cached_data.iter().zip(expected).enumerate() {
            assert!(
                (actual - exp).abs() < 1e-4,
                "MLA cached output mismatch at step {step}, dim {i}: actual {actual}, expected {exp}"
            );
        }
    }
}

#[test]
fn test_mla_multi_token_cached_chunk_matches_forward() {
    let d = 16;
    let (h, dh) = (2, 8);
    let mut rng = Rng::new(1234);

    let mut cfg = MlaConfig::new(d, h, dh);
    cfg.kv_lora_rank = 8;
    cfg.qk_rope_head_dim = 4;
    cfg.soft_cap = Some(15.0);

    let mla = MlaAttention::new(cfg, 0.02, &mut rng);
    let rope = Rope::new(4, 10000.0);

    let mut cache = MlaCache::new(8, 4);

    // 1. Подаем сразу чанк из 4 токенов (t = 4 > 1) в forward_cached
    let chunk1 = Tensor::randn(&[1, 4, d], 0.5, &mut rng);
    let out_cached1 = mla.forward_cached(&chunk1, &rope, &mut cache);
    assert_eq!(out_cached1.shape(), &[1, 4, d]);
    assert_eq!(cache.len(), 4);

    let out_full1 = mla.forward(&chunk1, &rope);
    assert_eq!(out_full1.shape(), &[1, 4, d]);

    // Проверяем строгое совпадение с forward благодаря causal mask
    let d_c1 = out_cached1.data();
    let d_f1 = out_full1.data();
    for (i, (&a, &b)) in d_c1.iter().zip(d_f1.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "Chunk 1 mismatch at index {i}: cached {a}, full {b}"
        );
    }

    // 2. Добавляем второй чанк из 2 токенов поверх уже заполненного кэша
    let chunk2 = Tensor::randn(&[1, 2, d], 0.5, &mut rng);
    let out_cached2 = mla.forward_cached(&chunk2, &rope, &mut cache);
    assert_eq!(out_cached2.shape(), &[1, 2, d]);
    assert_eq!(cache.len(), 6);

    // Полный forward по всем 6 токенам
    let mut full_6 = chunk1.data().to_vec();
    full_6.extend_from_slice(&chunk2.data());
    let full_tensor = Tensor::from_vec(full_6, &[1, 6, d]);
    let full_out_6 = mla.forward(&full_tensor, &rope);
    let d_f_last2 = &full_out_6.data()[4 * d..6 * d];
    let d_c2 = out_cached2.data();

    for (i, (&a, &b)) in d_c2.iter().zip(d_f_last2).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "Chunk 2 continuation mismatch at index {i}: cached {a}, full {b}"
        );
    }
}

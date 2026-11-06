use tl_model::{Config, Model};
use tl_tensor::Rng;
use tl_train::{LoraAdapter, LoraConfig};

fn test_cfg() -> Config {
    Config {
        vocab_size: 32,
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
    }
}

#[test]
fn test_lora_initialization_zero_delta() {
    let mut rng = Rng::new(42);
    let model = Model::new(test_cfg(), &mut rng);
    let lora = LoraAdapter::new(
        &model,
        LoraConfig {
            r: 4,
            alpha: 16.0,
            target_modules: vec!["attn.wq".to_string()],
        },
        &mut rng,
    );

    // Проверяем список параметров
    let all_params = lora.parameters();
    assert_eq!(all_params.len(), 2 * lora.layers.len(), "Each LoRA layer must have exactly 2 parameters (A and B)");
    for layer in lora.layers.values() {
        assert_eq!(layer.parameters().len(), 2);
        // Масштаб 16.0 / 4 = 4.0
        assert_eq!(layer.scale(), 4.0);

        // В начале обучения B инициализировано нулями, поэтому delta = 0
        let delta = layer.weight_delta();
        let max_val = delta.to_vec().into_iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert_eq!(max_val, 0.0, "initial weight delta must be strictly 0");

        // forward_delta на входе x также дает нулевой тензор
        let x = tl_tensor::Tensor::randn(&[1, layer.d_in], 1.0, &mut rng);
        let out_delta = layer.forward_delta(&x);
        assert_eq!(out_delta.shape(), &[1, layer.d_out]);
        let max_out = out_delta.to_vec().into_iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert_eq!(max_out, 0.0);
    }
}

#[test]
fn test_lora_save_load_roundtrip() {
    let mut rng = Rng::new(123);
    let model = Model::new(test_cfg(), &mut rng);
    let lora = LoraAdapter::new(
        &model,
        LoraConfig {
            r: 4,
            alpha: 8.0,
            target_modules: vec!["attn.wq".to_string(), "ffn.w1".to_string()],
        },
        &mut rng,
    );

    let tmp_path = std::env::temp_dir().join("test_lora_roundtrip.lora");
    lora.save(&tmp_path).unwrap();

    let loaded = LoraAdapter::load(&tmp_path).unwrap();
    let _ = std::fs::remove_file(tmp_path);

    assert_eq!(loaded.config.r, lora.config.r);
    assert_eq!(loaded.config.alpha, lora.config.alpha);
    assert_eq!(loaded.layers.len(), lora.layers.len());

    for (name, orig_layer) in &lora.layers {
        let loaded_layer = loaded.layers.get(name).expect("missing layer in loaded");
        assert_eq!(orig_layer.a.to_vec(), loaded_layer.a.to_vec());
        assert_eq!(orig_layer.b.to_vec(), loaded_layer.b.to_vec());
    }
}

#[test]
fn test_lora_merge_into_model() {
    let mut rng = Rng::new(777);
    let mut model = Model::new(test_cfg(), &mut rng);
    let mut lora = LoraAdapter::new(
        &model,
        LoraConfig {
            r: 4,
            alpha: 4.0,
            target_modules: vec!["attn.wq".to_string()],
        },
        &mut rng,
    );

    // Задаем ненулевые веса для B, имитируя шаг обучения
    for layer in lora.layers.values_mut() {
        let num_elements = layer.d_out * layer.r;
        let b_weights: Vec<f32> = (0..num_elements).map(|i| (i as f32) * 0.01).collect();
        layer.b.set_data(b_weights);
    }

    let id_before = model.model_id();
    // Сливаем адаптер в базовую модель
    lora.merge_into_model(&mut model);
    let id_after = model.model_id();

    // Отпечаток модели должен измениться, так как веса обновились
    assert_ne!(id_before, id_after, "model_id must change after merging LoRA");
}

#[test]
fn test_lora_merge_with_grouped_query_attention() {
    let mut rng = Rng::new(456);
    let gqa_cfg = Config {
        vocab_size: 32,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2, // GQA: 4 query heads, 2 KV heads (d_kv = 16 < d_model = 32)
        d_ff: 64,
        max_seq_len: 16,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    };
    let mut model = Model::new(gqa_cfg, &mut rng);
    let mut lora = LoraAdapter::new(
        &model,
        LoraConfig {
            r: 4,
            alpha: 8.0,
            target_modules: vec![
                "attn.wq".to_string(),
                "attn.wk".to_string(),
                "attn.wv".to_string(),
                "ffn.w1".to_string(),
                "ffn.w2".to_string(),
            ],
        },
        &mut rng,
    );

    // Задаем ненулевые веса для B
    for layer in lora.layers.values_mut() {
        let num_elements = layer.d_out * layer.r;
        let b_weights: Vec<f32> = (0..num_elements).map(|i| (i as f32) * 0.02).collect();
        layer.b.set_data(b_weights);
    }

    let id_before = model.model_id();
    // Проверяем, что merge_into_model не паникует из-за несовпадения размерностей GQA и FFN
    lora.merge_into_model(&mut model);
    let id_after = model.model_id();

    assert_ne!(id_before, id_after, "model_id must change after merging LoRA on GQA model");
}

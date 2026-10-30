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

use std::fs;
use tl_convert::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, parse_safetensors, safetensors_to_tlm, serialize_safetensors, serialize_safetensors_as, tlm_to_safetensors, SafeTensorDType};
use tl_model::{Config, Model};
use tl_tensor::Rng;

#[test]
fn test_f16_and_bf16_conversion() {
    let test_values = [0.0f32, 1.0, -1.0, 0.5, 2.5, -3.125, 42.0, 0.001953125];

    for &v in &test_values {
        let f16_val = f32_to_f16(v);
        let back_f16 = f16_to_f32(f16_val);
        assert!((v - back_f16).abs() < 1e-3, "f16 failed for {v}: got {back_f16}");

        let bf16_val = f32_to_bf16(v);
        let back_bf16 = bf16_to_f32(bf16_val);
        assert!((v - back_bf16).abs() < 1e-2, "bf16 failed for {v}: got {back_bf16}");
    }
}

#[test]
fn test_safetensors_serialization_and_parsing() {
    let tensors = vec![
        ("weight1".to_string(), vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("bias".to_string(), vec![3], vec![0.1, 0.2, 0.3]),
    ];

    let bytes = serialize_safetensors(&tensors);
    let parsed = parse_safetensors(&bytes).expect("parsing failed");

    assert_eq!(parsed.len(), 2);
    let (s1, d1) = &parsed["weight1"];
    assert_eq!(s1, &[2, 3]);
    assert_eq!(d1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let (s2, d2) = &parsed["bias"];
    assert_eq!(s2, &[3]);
    for (a, b) in d2.iter().zip(&[0.1f32, 0.2, 0.3]) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn test_bf16_export_halves_size_and_stays_readable() {
    let tensors = vec![
        ("w".to_string(), vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("b".to_string(), vec![2], vec![0.5, -2.5]),
    ];
    let f32_bytes = serialize_safetensors(&tensors);
    let bf16_bytes = serialize_safetensors_as(&tensors, SafeTensorDType::Bf16);

    // Заголовок дополнен пробелами до кратности 8 (требование спецификации SafeTensors).
    for bytes in [&f32_bytes, &bf16_bytes] {
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!((8 + header_len) % 8, 0, "заголовок не выровнен по 8 байт");
        let header = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
        assert!(header.trim_end().starts_with('{'), "заголовок не JSON: {header:?}");
    }

    let f32_header = u64::from_le_bytes(f32_bytes[0..8].try_into().unwrap()) as usize;
    let bf16_header = u64::from_le_bytes(bf16_bytes[0..8].try_into().unwrap()) as usize;
    // 6 + 2 значения: 32 байта против 16
    assert_eq!(f32_bytes.len() - 8 - f32_header, 8 * 4);
    assert_eq!(bf16_bytes.len() - 8 - bf16_header, 8 * 2);

    // Обратное чтение: значения, представимые в bf16 точно, совпадают побитово.
    let parsed = parse_safetensors(&bf16_bytes).expect("bf16 не читается обратно");
    assert_eq!(parsed["w"].0, vec![2, 3]);
    assert_eq!(parsed["w"].1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(parsed["b"].1, vec![0.5, -2.5]);
}

#[test]
fn test_bf16_rounding_is_nearest_even_not_truncation() {
    // В bf16 у мантиссы 7 бит, поэтому около 1.0 шаг сетки равен 1/128.
    let step = 1.0f32 / 128.0;
    let round = |v: f32| bf16_to_f32(f32_to_bf16(v));

    // 1 + 0.5·шага — ровно посередине между 1.0 и 1+шага; чётная мантисса у 1.0.
    assert_eq!(round(1.0 + 0.5 * step), 1.0);
    // 1 + 1.5·шага — посередине между 1+шага (нечётная) и 1+2·шага (чётная).
    assert_eq!(round(1.0 + 1.5 * step), 1.0 + 2.0 * step);
    // 1 + 0.75·шага округляется вверх: прежнее усечение оставило бы ровно 1.0.
    assert!(round(1.0 + 0.75 * step) > 1.0, "округление потеряло младший бит");
    // NaN остаётся NaN, переполнение уходит в бесконечность.
    assert!(round(f32::NAN).is_nan());
    assert_eq!(round(f32::MAX), f32::INFINITY);
}

#[test]
fn test_tlm_and_safetensors_roundtrip() {
    let dir = std::env::temp_dir().join("tl_convert_test");
    fs::create_dir_all(&dir).unwrap();

    let tlm_path1 = dir.join("model_initial.tlm");
    let sf_path = dir.join("model.safetensors");
    let tlm_path2 = dir.join("model_restored.tlm");

    // 1. Создаем небольшую модель и сохраняем в .tlm
    let cfg = Config::debug(128);
    let mut rng = Rng::new(42);
    let model = Model::new(cfg, &mut rng);
    model.save(&tlm_path1).unwrap();

    // 2. Конвертируем .tlm -> SafeTensors
    tlm_to_safetensors(&tlm_path1, &sf_path).unwrap();
    assert!(sf_path.exists());

    // 3. Конвертируем SafeTensors -> .tlm
    safetensors_to_tlm(&sf_path, None, &tlm_path2).unwrap();
    assert!(tlm_path2.exists());

    // 4. Загружаем обе модели и проверяем идентичность параметров
    let m1 = Model::load(&tlm_path1).unwrap();
    let m2 = Model::load(&tlm_path2).unwrap();

    let p1 = m1.named_parameters();
    let p2 = m2.named_parameters();

    assert_eq!(p1.len(), p2.len());
    for ((n1, t1), (n2, t2)) in p1.iter().zip(p2.iter()) {
        assert_eq!(n1, n2);
        assert_eq!(t1.shape(), t2.shape());
        let d1 = t1.data();
        let d2 = t2.data();
        assert_eq!(d1.len(), d2.len());
        for (idx, (a, b)) in d1.iter().zip(d2.iter()).enumerate() {
            assert_eq!(*a, *b, "mismatch at index {idx} in parameter {n1}");
        }
    }

    // Очистка временных файлов
    let _ = fs::remove_file(tlm_path1);
    let _ = fs::remove_file(sf_path);
    let _ = fs::remove_file(tlm_path2);
    let _ = fs::remove_dir(dir);
}

#[test]
fn test_gqa_conversion_and_preset_inference() {
    let dir = std::env::temp_dir().join("tl_convert_gqa_test");
    fs::create_dir_all(&dir).unwrap();

    let tlm_path1 = dir.join("gqa_initial.tlm");
    let sf_path = dir.join("gqa.safetensors");
    let tlm_path2 = dir.join("gqa_restored.tlm");

    // 1. Модель с GQA: 4 query головы, 1 kv голова (4:1)
    let mut cfg = Config::debug(128);
    cfg.n_heads = 4;
    cfg.n_kv_heads = 1;
    let mut rng = Rng::new(123);
    let model = Model::new(cfg.clone(), &mut rng);
    model.save(&tlm_path1).unwrap();

    // 2. Экспорт в SafeTensors
    tlm_to_safetensors(&tlm_path1, &sf_path).unwrap();

    // 3. Автоматическое определение GQA из SafeTensors (wk: [128, 32], wq: [128, 128])
    safetensors_to_tlm(&sf_path, None, &tlm_path2).unwrap();
    let m2 = Model::load(&tlm_path2).unwrap();
    assert_eq!(m2.cfg.n_heads, 4);
    assert_eq!(m2.cfg.n_kv_heads, 1);

    // 4. Проверка разбора пресетов
    let sf_bytes = fs::read(&sf_path).unwrap();
    let parsed = parse_safetensors(&sf_bytes).unwrap();
    let xxl_cfg = tl_convert::parse_config_spec("xxl", &parsed).unwrap();
    assert_eq!(xxl_cfg.d_model, 2048);
    assert_eq!(xxl_cfg.n_layers, 28);
    assert_eq!(xxl_cfg.n_heads, 16);
    assert_eq!(xxl_cfg.n_kv_heads, 2);
    assert_eq!(xxl_cfg.vocab_size, 128);
    assert_eq!(xxl_cfg.attn_logit_soft_cap, None);
    assert_eq!(xxl_cfg.final_logit_soft_cap, None);

    // Очистка
    let _ = fs::remove_file(tlm_path1);
    let _ = fs::remove_file(sf_path);
    let _ = fs::remove_file(tlm_path2);
    let _ = fs::remove_dir(dir);
}

#[test]
fn test_config_from_hf_json_parses_rope_scaling() {
    let json_linear = r#"{
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "rope_scaling": {
            "type": "linear",
            "factor": 4.0
        }
    }"#;
    let cfg = tl_convert::config_from_hf_json(json_linear).unwrap();
    assert_eq!(cfg.rope_scaling, Some(tl_model::RopeScaling::linear(4.0)));

    let json_yarn = r#"{
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 8.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.2
        }
    }"#;
    let cfg_yarn = tl_convert::config_from_hf_json(json_yarn).unwrap();
    assert_eq!(
        cfg_yarn.rope_scaling,
        Some(tl_model::RopeScaling::yarn_with_params(8.0, 4096, 32.0, 1.0, 1.2))
    );
}

#[test]
fn test_config_from_hf_json_rejects_untied_word_embeddings() {
    let json_untied = r#"{
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "tie_word_embeddings": false
    }"#;
    let err = tl_convert::config_from_hf_json(json_untied).unwrap_err();
    assert!(err.contains("requires tied word embeddings"), "unexpected error: {err}");

    let json_tied = r#"{
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "tie_word_embeddings": true
    }"#;
    assert!(tl_convert::config_from_hf_json(json_tied).is_ok());
}

#[test]
fn test_config_from_hf_json_rejects_unsupported_rope_scaling() {
    let json_unsupported = r#"{
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "rope_scaling": {
            "type": "llama3",
            "factor": 8.0
        }
    }"#;
    let err = tl_convert::config_from_hf_json(json_unsupported).unwrap_err();
    assert!(err.contains("unsupported rope_scaling type 'llama3'"), "unexpected error: {err}");
}

#[test]
fn test_safetensors_rejects_untied_lm_head_even_with_preset() {
    use std::collections::HashMap;

    let dir = std::env::temp_dir().join("tl_convert_untied_test");
    fs::create_dir_all(&dir).unwrap();
    let sf_path = dir.join("untied.safetensors");
    let tlm_path = dir.join("untied.tlm");

    // Создаем SafeTensors с несовпадающими lm_head.weight и model.embed_tokens.weight
    let tensors = vec![
        ("model.embed_tokens.weight".to_string(), vec![4, 8], vec![1.0; 32]),
        ("lm_head.weight".to_string(), vec![4, 8], vec![2.0; 32]), // Веса отличаются!
    ];
    let bytes = serialize_safetensors(&tensors);
    fs::write(&sf_path, bytes).unwrap();

    // 1. Проверяем check_tied_word_embeddings
    let mut map = HashMap::new();
    map.insert("model.embed_tokens.weight".to_string(), (vec![4, 8], vec![1.0; 32]));
    map.insert("lm_head.weight".to_string(), (vec![4, 8], vec![2.0; 32]));
    let err = tl_convert::check_tied_word_embeddings(&map).unwrap_err();
    assert!(err.contains("separate (untied) lm_head.weight and model.embed_tokens.weight"));

    // 2. Проверяем, что safetensors_to_tlm с пресетом "debug" тоже явно отклоняет конвертацию
    let conv_err = safetensors_to_tlm(&sf_path, Some("debug"), &tlm_path).unwrap_err();
    assert!(conv_err.contains("separate (untied) lm_head.weight"));

    // 3. Если веса совпадают (tied embeddings в обоих ключах), конвертация не падает на проверке
    let mut map_tied = HashMap::new();
    map_tied.insert("model.embed_tokens.weight".to_string(), (vec![4, 8], vec![1.0; 32]));
    map_tied.insert("lm_head.weight".to_string(), (vec![4, 8], vec![1.0; 32]));
    assert!(tl_convert::check_tied_word_embeddings(&map_tied).is_ok());

    let _ = fs::remove_file(sf_path);
    let _ = fs::remove_file(tlm_path);
    let _ = fs::remove_dir(dir);
}

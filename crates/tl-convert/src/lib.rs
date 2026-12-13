//! tl-convert: конвертер весов между форматами HuggingFace SafeTensors и tinyllm (.tlm).
//!
//! Написан на 100% чистом Rust без сторонних ML-библиотек и без единой строчки Python.
//! Поддерживает типы данных F32, F16 и BF16, а также двустороннюю конвертацию SafeTensors <-> .tlm.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tl_model::{Config, Model};
use tl_tensor::Rng;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SafeTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Преобразует IEEE 754 half-precision (16-бит) число в стандартный f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut m = mant;
            let mut e = 0;
            while (m & 0x400) == 0 {
                m <<= 1;
                e += 1;
            }
            m &= 0x3ff;
            let f_exp = (127 - 15 + 1 - e) << 23;
            let f_mant = m << 13;
            f32::from_bits((sign << 31) | f_exp | f_mant)
        }
    } else if exp == 31 {
        let f_exp = 0xff << 23;
        let f_mant = mant << 13;
        f32::from_bits((sign << 31) | f_exp | f_mant)
    } else {
        let f_exp = (exp + 127 - 15) << 23;
        let f_mant = mant << 13;
        f32::from_bits((sign << 31) | f_exp | f_mant)
    }
}

/// Преобразует standard f32 в IEEE 754 half-precision (16-бит u16).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;

    if exp == 0xff {
        // NaN / Inf
        let m = if mant != 0 { 0x200 } else { 0 };
        return ((sign << 15) | (0x1f << 10) | m) as u16;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        // Overflow to infinity
        return ((sign << 15) | (0x1f << 10)) as u16;
    }
    if new_exp <= 0 {
        // Underflow to subnormal or zero
        if new_exp < -10 {
            return (sign << 15) as u16;
        }
        let m = (mant | 0x80_0000) >> (1 - new_exp + 13);
        return ((sign << 15) | m) as u16;
    }

    let new_mant = mant >> 13;
    ((sign << 15) | ((new_exp as u32) << 10) | new_mant) as u16
}

/// Преобразует Brain Floating Point (16-бит bfloat16) число в f32.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Преобразует standard f32 в bfloat16 с округлением к ближайшему чётному.
///
/// Так же округляют PyTorch и Hugging Face. Прежнее усечение (просто старшие 16 бит)
/// систематически уменьшало по модулю каждый вес: суммарная ошибка одного знака.
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        // сохраняем NaN и выставляем тихий бит мантиссы
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

pub type SafeTensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Читает файл SafeTensors из байтов памяти и возвращает карту тензоров `[name -> (shape, data)]`.
pub fn parse_safetensors(bytes: &[u8]) -> Result<SafeTensorMap, String> {
    if bytes.len() < 8 {
        return Err("SafeTensors file too small (less than 8 bytes)".into());
    }

    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if bytes.len() < 8 + header_len {
        return Err("corrupted SafeTensors file: header exceeds file size".into());
    }

    let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| format!("invalid UTF-8 in SafeTensors header: {e}"))?;

    let meta_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
        .map_err(|e| format!("invalid JSON header: {e}"))?;

    let data_start = 8 + header_len;
    let raw_payload = &bytes[data_start..];

    let mut result = HashMap::new();

    for (name, val) in meta_map {
        if name == "__metadata__" {
            continue;
        }
        let meta: SafeTensorMeta = serde_json::from_value(val)
            .map_err(|e| format!("failed to parse metadata for {name}: {e}"))?;

        let [start, end] = meta.data_offsets;
        if end > raw_payload.len() || start > end {
            return Err(format!("invalid data offsets [{start}, {end}] for tensor {name}"));
        }

        let tensor_bytes = &raw_payload[start..end];
        let num_elements: usize = meta.shape.iter().product();

        let data = match meta.dtype.as_str() {
            "F32" => {
                if tensor_bytes.len() != num_elements * 4 {
                    return Err(format!("byte size mismatch for F32 tensor {name}"));
                }
                tensor_bytes
                    .as_chunks::<4>().0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            }
            "F16" => {
                if tensor_bytes.len() != num_elements * 2 {
                    return Err(format!("byte size mismatch for F16 tensor {name}"));
                }
                tensor_bytes
                    .as_chunks::<2>().0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect()
            }
            "BF16" => {
                if tensor_bytes.len() != num_elements * 2 {
                    return Err(format!("byte size mismatch for BF16 tensor {name}"));
                }
                tensor_bytes
                    .as_chunks::<2>().0
                    .iter()
                    .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                    .collect()
            }
            other => return Err(format!("unsupported dtype {other} for tensor {name}")),
        };

        result.insert(name, (meta.shape, data));
    }

    Ok(result)
}

/// Проверяет совпадение весов между lm_head и embed_tokens в SafeTensors.
/// Tinyllm архитектурно использует tied word embeddings (входные и выходные эмбеддинги разделяют матрицу весов).
/// Если в файле SafeTensors присутствуют и lm_head, и embed_tokens, и их веса различаются,
/// функция возвращает ошибку, предотвращая запись некорректных весов в модель.
pub fn check_tied_word_embeddings(
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<(), String> {
    let lm_head = tensors.get("lm_head.weight").or_else(|| tensors.get("lm_head"));
    let embed = tensors
        .get("model.embed_tokens.weight")
        .or_else(|| tensors.get("tok_emb.weight"))
        .or_else(|| tensors.get("tok_emb"));

    if let (Some((lm_shape, lm_data)), Some((emb_shape, emb_data))) = (lm_head, embed) {
        let same_shape = lm_shape == emb_shape;
        let transposed_shape = lm_shape.len() == 2
            && emb_shape.len() == 2
            && lm_shape[0] == emb_shape[1]
            && lm_shape[1] == emb_shape[0];

        if !same_shape && !transposed_shape {
            return Err(format!(
                "tinyllm requires tied word embeddings: lm_head shape {:?} does not match embed_tokens shape {:?}",
                lm_shape, emb_shape
            ));
        }

        let is_identical = if same_shape {
            lm_data == emb_data
        } else {
            let (v, d) = (lm_shape[0], lm_shape[1]);
            (0..v).all(|r| (0..d).all(|c| lm_data[r * d + c] == emb_data[c * v + r]))
        };

        if !is_identical {
            return Err(
                "tinyllm requires tied word embeddings, but safetensors contains separate (untied) lm_head.weight and model.embed_tokens.weight".to_string()
            );
        }
    }
    Ok(())
}

/// Сопоставляет стандартные имена тензоров HuggingFace (Llama / Qwen) с именами tinyllm.
pub fn map_hf_to_tlm(hf_name: &str) -> Option<String> {
    if hf_name == "model.embed_tokens.weight" || hf_name == "tok_emb.weight" || hf_name == "tok_emb" {
        return Some("tok_emb".to_string());
    }
    if hf_name == "model.norm.weight" {
        return Some("norm.gamma".to_string());
    }

    if let Some(rest) = hf_name.strip_prefix("model.layers.") {
        let (layer_str, suffix) = rest.split_once('.')?;
        let layer_idx = layer_str.parse::<usize>().ok()?;

        let mapped_suffix = match suffix {
            "input_layernorm.weight" => "attn_norm.gamma",
            "post_attention_layernorm.weight" => "ffn_norm.gamma",
            "self_attn.q_proj.weight" => "attn.wq",
            "self_attn.k_proj.weight" => "attn.wk",
            "self_attn.v_proj.weight" => "attn.wv",
            "self_attn.o_proj.weight" => "attn.wo",
            "self_attn.q_proj.bias" => "attn.bq",
            "self_attn.k_proj.bias" => "attn.bk",
            "self_attn.v_proj.bias" => "attn.bv",
            "mlp.gate_proj.weight" => "ffn.w1",
            "mlp.down_proj.weight" => "ffn.w2",
            "mlp.up_proj.weight" => "ffn.w3",
            _ => return None,
        };

        return Some(format!("blocks.{layer_idx}.{mapped_suffix}"));
    }

    None
}

/// Тип хранения весов в файле SafeTensors при экспорте.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SafeTensorDType {
    /// 4 байта на вес, без потерь.
    #[default]
    F32,
    /// 2 байта на вес: диапазон как у f32, но 8 бит мантиссы (~3 знака).
    Bf16,
}

impl SafeTensorDType {
    /// Метка типа в заголовке SafeTensors.
    pub fn tag(self) -> &'static str {
        match self {
            SafeTensorDType::F32 => "F32",
            SafeTensorDType::Bf16 => "BF16",
        }
    }

    /// Байт на один вес.
    pub fn width(self) -> usize {
        match self {
            SafeTensorDType::F32 => 4,
            SafeTensorDType::Bf16 => 2,
        }
    }
}

/// Экспортирует список тензоров в бинарный формат SafeTensors с выбранным типом хранения.
pub fn serialize_safetensors_as(
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    dtype: SafeTensorDType,
) -> Vec<u8> {
    let width = dtype.width();
    let mut meta_map = serde_json::Map::new();
    let mut offset = 0usize;

    for (name, shape, data) in tensors {
        let byte_len = data.len() * width;
        let mut t_meta = serde_json::Map::new();
        t_meta.insert("dtype".into(), serde_json::Value::String(dtype.tag().into()));
        t_meta.insert(
            "shape".into(),
            serde_json::Value::Array(shape.iter().map(|&s| serde_json::Value::from(s)).collect()),
        );
        t_meta.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(offset),
                serde_json::Value::from(offset + byte_len),
            ]),
        );
        meta_map.insert(name.clone(), serde_json::Value::Object(t_meta));
        offset += byte_len;
    }

    // Спецификация SafeTensors: заголовок дополняется пробелами так, чтобы данные
    // начинались с адреса, кратного 8 (8 + длина заголовка ≡ 0 mod 8).
    let mut header_json = serde_json::to_string(&meta_map).unwrap();
    let padding = (8 - (8 + header_json.len()) % 8) % 8;
    header_json.extend(std::iter::repeat_n(' ', padding));
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);

    for (_, _, data) in tensors {
        match dtype {
            SafeTensorDType::F32 => {
                for &val in data {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            SafeTensorDType::Bf16 => {
                for &val in data {
                    out.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
                }
            }
        }
    }

    out
}

/// Экспортирует список тензоров в SafeTensors без потерь (F32).
pub fn serialize_safetensors(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    serialize_safetensors_as(tensors, SafeTensorDType::F32)
}

/// Парсит конфигурацию HuggingFace config.json в tinyllm Config.
pub fn config_from_hf_json(json_str: &str) -> Result<Config, String> {
    let v: serde_json::Value = serde_json::from_str(json_str).map_err(|e| e.to_string())?;

    if let Some(false) = v.get("tie_word_embeddings").and_then(|x| x.as_bool()) {
        return Err("tinyllm requires tied word embeddings (tie_word_embeddings must be true)".into());
    }

    let vocab_size = v.get("vocab_size").and_then(|x| x.as_u64()).unwrap_or(32000) as usize;
    let d_model = v.get("hidden_size").and_then(|x| x.as_u64()).ok_or("missing hidden_size")? as usize;
    let n_layers = v.get("num_hidden_layers").and_then(|x| x.as_u64()).ok_or("missing num_hidden_layers")? as usize;
    let n_heads = v.get("num_attention_heads").and_then(|x| x.as_u64()).ok_or("missing num_attention_heads")? as usize;
    let n_kv_heads = v.get("num_key_value_heads").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(n_heads);
    let d_ff = v.get("intermediate_size").and_then(|x| x.as_u64()).unwrap_or((d_model * 4) as u64) as usize;
    let max_seq_len = v.get("max_position_embeddings").and_then(|x| x.as_u64()).unwrap_or(2048) as usize;
    let rope_base = v.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(10000.0) as f32;
    let norm_eps = v.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5) as f32;
    let qkv_bias = v.get("attention_bias").and_then(|x| x.as_bool()).unwrap_or(false);
    let attn_logit_soft_cap = v.get("attn_logit_softcapping").and_then(|x| x.as_f64()).map(|x| x as f32);
    let final_logit_soft_cap = v.get("final_logit_softcapping").and_then(|x| x.as_f64()).map(|x| x as f32);
    let rope_scaling = if let Some(r) = v.get("rope_scaling") {
        if r.is_null() {
            None
        } else if let Some(obj) = r.as_object() {
            let type_str = obj
                .get("rope_type")
                .or_else(|| obj.get("type"))
                .and_then(|t| t.as_str())
                .ok_or_else(|| "rope_scaling specified without type or rope_type".to_string())?;
            let factor = obj
                .get("factor")
                .and_then(|f| f.as_f64())
                .map(|f| f as f32)
                .ok_or_else(|| format!("rope_scaling type '{type_str}' missing factor"))?;
            match type_str.to_lowercase().as_str() {
                "linear" => Some(tl_model::RopeScaling::linear(factor)),
                "yarn" => {
                    let orig = obj
                        .get("original_max_position_embeddings")
                        .or_else(|| obj.get("original_max_seq_len"))
                        .and_then(|m| m.as_u64())
                        .unwrap_or(2048) as usize;
                    let beta_fast = obj.get("beta_fast").and_then(|b| b.as_f64()).map(|b| b as f32).unwrap_or(32.0);
                    let beta_slow = obj.get("beta_slow").and_then(|b| b.as_f64()).map(|b| b as f32).unwrap_or(1.0);
                    let mscale = obj.get("mscale").and_then(|m| m.as_f64()).map(|m| m as f32).unwrap_or(1.0);
                    Some(tl_model::RopeScaling::yarn_with_params(factor, orig, beta_fast, beta_slow, mscale))
                }
                other => {
                    return Err(format!(
                        "unsupported rope_scaling type '{other}'; tinyllm only supports 'linear' and 'yarn'"
                    ));
                }
            }
        } else {
            return Err("rope_scaling must be a JSON object or null".into());
        }
    } else {
        None
    };

    Ok(Config {
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        d_ff,
        max_seq_len,
        rope_base,
        norm_eps,
        copy_head: false,
        qkv_bias,
        attn_logit_soft_cap,
        final_logit_soft_cap,
        rope_scaling,
    })
}

/// Разбирает спецификацию конфигурации: имя пресета (debug, small, medium, base, large, xl, xxl)
/// или путь к файлу конфигурации JSON (HuggingFace config.json).
pub fn parse_config_spec(
    spec: &str,
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<Config, String> {
    let mut vocab_size = 32000;
    let mut has_bias = false;

    for (name, (shape, _)) in tensors {
        if (name == "model.embed_tokens.weight" || name == "tok_emb.weight" || name == "tok_emb")
            && shape.len() == 2
        {
            vocab_size = shape[0];
        }
        if name.ends_with(".q_proj.bias") || name.ends_with(".attn.bq") {
            has_bias = true;
        }
    }

    if let Some(mut preset_cfg) = Config::from_preset(spec, vocab_size) {
        if has_bias {
            preset_cfg.qkv_bias = true;
        }
        return Ok(preset_cfg);
    }

    let path = Path::new(spec);
    if path.exists() || spec.ends_with(".json") {
        let json_str = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read config file '{spec}': {e}"))?;
        return config_from_hf_json(&json_str);
    }

    Err(format!(
        "unknown config preset or file not found: '{spec}' (presets: debug, small, medium, base, large/500m, xl/1b, xxl/1.5b or path to config.json)"
    ))
}

/// Автоматически выводит параметры модели из размерностей тензоров SafeTensors.
pub fn infer_config_from_safetensors(
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<Config, String> {
    let mut vocab_size = 32000;
    let mut d_model = 0;
    let mut d_ff = 0;
    let mut max_layer = 0;
    let mut has_bias = false;
    let mut wq_shape: Option<Vec<usize>> = None;
    let mut wk_shape: Option<Vec<usize>> = None;

    for (name, (shape, _)) in tensors {
        if (name == "model.embed_tokens.weight" || name == "tok_emb.weight" || name == "tok_emb")
            && shape.len() == 2
        {
            vocab_size = shape[0];
            d_model = shape[1];
        }
        if (name.contains("mlp.down_proj.weight") || name.contains("ffn.w2"))
            && shape.len() == 2
        {
            // HF down_proj: [d_model, intermediate_size], tlm: [intermediate_size, d_model]
            d_ff = shape[0].max(shape[1]);
            if d_model == 0 {
                d_model = shape[0].min(shape[1]);
            }
        }
        if (name.ends_with(".attn.wq") || name.ends_with(".self_attn.q_proj.weight"))
            && shape.len() == 2
            && wq_shape.is_none()
        {
            wq_shape = Some(shape.clone());
        }
        if (name.ends_with(".attn.wk") || name.ends_with(".self_attn.k_proj.weight"))
            && shape.len() == 2
            && wk_shape.is_none()
        {
            wk_shape = Some(shape.clone());
        }
        if let Some(rest) = name.strip_prefix("model.layers.") {
            if let Some((idx_str, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_str.parse::<usize>() {
                    max_layer = max_layer.max(idx + 1);
                }
            }
        } else if let Some(rest) = name.strip_prefix("blocks.") {
            if let Some((idx_str, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_str.parse::<usize>() {
                    max_layer = max_layer.max(idx + 1);
                }
            }
        }
        if name.ends_with(".q_proj.bias") || name.ends_with(".attn.bq") {
            has_bias = true;
        }
    }

    if d_model == 0 {
        return Err("unable to deduce d_model from SafeTensors".into());
    }
    if max_layer == 0 {
        return Err("unable to deduce n_layers from SafeTensors".into());
    }

    // Проверяем точные архитектурные пресеты tinyllm или общий случай
    let mut cfg = if d_model == 2048 && max_layer == 28 {
        Config::xxl(vocab_size)
    } else if d_model == 2048 && max_layer == 20 {
        Config::xl(vocab_size)
    } else if d_model == 1280 && max_layer == 24 {
        Config::large(vocab_size)
    } else if d_model == 768 && max_layer == 12 {
        Config::base(vocab_size)
    } else if d_model == 512 && max_layer == 8 {
        Config::medium(vocab_size)
    } else if d_model == 256 && max_layer == 4 {
        Config::small(vocab_size)
    } else if d_model == 128 && max_layer == 2 {
        Config::debug(vocab_size)
    } else {
        let q_dim = wq_shape.as_ref().map(|s| if s[0] == d_model { s[1] } else { s[0] }).unwrap_or(d_model);
        let head_dim = if q_dim > 0 && q_dim.is_multiple_of(128) && (d_model >= 2048 || q_dim / 128 <= 16) {
            128
        } else {
            64
        };
        let n_heads = (q_dim / head_dim).max(1);
        let n_kv_heads = if let Some(s) = &wk_shape {
            let kv_dim = if s[0] == d_model { s[1] } else { s[0] };
            (kv_dim / head_dim).max(1)
        } else {
            n_heads
        };
        let eff_d_ff = if d_ff > 0 { d_ff } else { d_model * 4 };

        Config {
            vocab_size,
            d_model,
            n_layers: max_layer,
            n_heads,
            n_kv_heads,
            d_ff: eff_d_ff,
            max_seq_len: 2048,
            rope_base: 10000.0,
            norm_eps: 1e-5,
            copy_head: false,
            qkv_bias: has_bias,
            attn_logit_soft_cap: None,
            final_logit_soft_cap: None,
            rope_scaling: None,
        }
    };

    // Уточняем параметры из фактических тензоров, если они отличаются от дефолтов пресета
    if let Some(s) = &wk_shape {
        let kv_dim = if s[0] == d_model { s[1] } else { s[0] };
        if cfg.head_dim() > 0 {
            cfg.n_kv_heads = (kv_dim / cfg.head_dim()).max(1);
        }
    }
    if d_ff > 0 {
        cfg.d_ff = d_ff;
    }
    cfg.qkv_bias = has_bias;

    Ok(cfg)
}

/// Загружает модель из формата .tlm и сохраняет в SafeTensors.
pub fn tlm_to_safetensors(tlm_path: &Path, safetensors_path: &Path) -> Result<(), String> {
    tlm_to_safetensors_as(tlm_path, safetensors_path, SafeTensorDType::F32)
}

/// Экспортирует .tlm в SafeTensors с выбранным типом хранения: f32 без потерь
/// или bf16 — вдвое меньше файл, точность ~3 значащие цифры (формат, в котором
/// публикуют веса Hugging Face).
pub fn tlm_to_safetensors_as(
    tlm_path: &Path,
    safetensors_path: &Path,
    dtype: SafeTensorDType,
) -> Result<(), String> {
    let model = Model::load(tlm_path).map_err(|e| e.to_string())?;
    let named_params = model.named_parameters();

    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = named_params
        .into_iter()
        .map(|(name, t)| (name, t.shape().to_vec(), t.data().to_vec()))
        .collect();

    let bytes = serialize_safetensors_as(&tensors, dtype);
    let mut file = File::create(safetensors_path).map_err(|e| e.to_string())?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    Ok(())
}

/// Загружает веса из SafeTensors и сохраняет их в формате .tlm.
pub fn safetensors_to_tlm(
    safetensors_path: &Path,
    config_spec: Option<&str>,
    tlm_path: &Path,
) -> Result<(), String> {
    let mut sf_file = File::open(safetensors_path).map_err(|e| format!("cannot open safetensors: {e}"))?;
    let mut sf_bytes = Vec::new();
    sf_file.read_to_end(&mut sf_bytes).map_err(|e| format!("cannot read safetensors: {e}"))?;

    let parsed = parse_safetensors(&sf_bytes)?;
    check_tied_word_embeddings(&parsed)?;

    let cfg = if let Some(spec) = config_spec {
        parse_config_spec(spec, &parsed)?
    } else {
        infer_config_from_safetensors(&parsed)?
    };

    let model = Model::new(cfg, &mut Rng::new(0));
    let named_params = model.named_parameters();

    let mut parsed_remapped = HashMap::new();
    let mut embed_tensor = None;
    for (name, (shape, data)) in parsed {
        if name == "model.embed_tokens.weight" || name == "tok_emb.weight" || name == "tok_emb" {
            embed_tensor = Some((shape, data));
        } else if name == "lm_head.weight" || name == "lm_head" {
            // Если embed_tokens ещё не найден, используем lm_head (проверенный на привязку)
            if embed_tensor.is_none() {
                embed_tensor = Some((shape, data));
            }
        } else if let Some(mapped) = map_hf_to_tlm(&name) {
            parsed_remapped.insert(mapped, (shape, data));
        } else {
            parsed_remapped.insert(name, (shape, data));
        }
    }
    if let Some((shape, data)) = embed_tensor {
        parsed_remapped.insert("tok_emb".to_string(), (shape, data));
    }

    for (name, tensor) in named_params {
        if let Some((shape, data)) = parsed_remapped.get(&name) {
            let t_shape = tensor.shape();
            if shape == t_shape {
                tensor.set_data(data.clone());
            } else if shape.len() == 2 && t_shape.len() == 2 && shape[0] == t_shape[1] && shape[1] == t_shape[0] {
                // PyTorch [out, in] -> tinyllm [in, out] транспонирование
                let rows = shape[0];
                let cols = shape[1];
                let mut transposed = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        transposed[c * rows + r] = data[r * cols + c];
                    }
                }
                tensor.set_data(transposed);
            } else {
                return Err(format!(
                    "shape mismatch for parameter {name}: expected {:?}, got {:?}",
                    t_shape, shape
                ));
            }
        } else {
            return Err(format!("parameter '{name}' not found in SafeTensors"));
        }
    }

    model.save(tlm_path).map_err(|e| format!("failed to save tlm: {e}"))?;
    Ok(())
}

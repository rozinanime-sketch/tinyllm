//! Свой формат весов (.tlm).
//!
//! ```text
//! b"TLLM"  u32 версия
//! u32 длина заголовка, заголовок: строки "ключ=значение" с конфигом модели
//! u32 число тензоров, затем для каждого:
//!     u32 длина имени, имя (UTF-8), u32 число осей, u32 × оси, f32 × данные
//! ```
//! Все числа little-endian.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use tl_tensor::Rng;

use crate::{Config, Model};

const MAGIC: &[u8; 4] = b"TLLM";
const VERSION: u32 = 1;
const VERSION_Q8: u32 = 2;
pub(crate) const VERSION_Q4: u32 = 3;
pub(crate) const VERSION_Q3: u32 = 4;
pub(crate) const VERSION_MIXED: u32 = 5;

#[derive(Debug)]
pub enum CheckpointError {
    Io(io::Error),
    Format(String),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckpointError::Io(e) => write!(f, "checkpoint I/O error: {e}"),
            CheckpointError::Format(m) => write!(f, "bad checkpoint: {m}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<io::Error> for CheckpointError {
    fn from(e: io::Error) -> Self {
        CheckpointError::Io(e)
    }
}

fn bad(msg: impl Into<String>) -> CheckpointError {
    CheckpointError::Format(msg.into())
}

impl Config {
    fn to_header(&self) -> String {
        let rope_scale_str = match &self.rope_scaling {
            None => "none".to_string(),
            Some(tl_nn::RopeScaling::Linear { factor }) => format!("linear:{factor}"),
            Some(tl_nn::RopeScaling::Yarn {
                factor,
                original_max_seq_len,
                beta_fast,
                beta_slow,
                mscale,
            }) => format!("yarn:{factor}:{original_max_seq_len}:{beta_fast}:{beta_slow}:{mscale}"),
        };
        format!(
            "vocab_size={}\nd_model={}\nn_layers={}\nn_heads={}\nn_kv_heads={}\nd_ff={}\nmax_seq_len={}\nrope_base={}\nnorm_eps={}\ncopy_head={}\nqkv_bias={}\nattn_logit_soft_cap={}\nfinal_logit_soft_cap={}\nrope_scaling={}\n",
            self.vocab_size,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.d_ff,
            self.max_seq_len,
            self.rope_base,
            self.norm_eps,
            self.copy_head as u8,
            self.qkv_bias as u8,
            self.attn_logit_soft_cap.unwrap_or(0.0),
            self.final_logit_soft_cap.unwrap_or(0.0),
            rope_scale_str,
        )
    }

    /// Уникальный 64-битный хэш архитектуры и конфигурации модели.
    /// Позволяет безопасно изолировать записи префиксного кэша разных моделей.
    pub fn model_id(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.to_header().hash(&mut hasher);
        hasher.finish()
    }

    fn from_header(text: &str) -> Result<Config, CheckpointError> {
        let get = |key: &str| -> Result<&str, CheckpointError> {
            text.lines()
                .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
                .ok_or_else(|| bad(format!("missing '{key}' in header")))
        };
        let int = |key: &str| get(key)?.parse::<usize>().map_err(|_| bad(format!("bad '{key}'")));
        let float = |key: &str| get(key)?.parse::<f32>().map_err(|_| bad(format!("bad '{key}'")));
        let n_heads = int("n_heads")?;
        let n_kv_heads = get("n_kv_heads").map_or(Ok(n_heads), |v| v.parse::<usize>().map_err(|_| bad("bad 'n_kv_heads'")))?;
        let qkv_bias = get("qkv_bias").map_or(Ok(false), |v| match v {
            "0" => Ok(false),
            "1" => Ok(true),
            _ => Err(bad("bad 'qkv_bias'")),
        })?;
        let attn_logit_soft_cap = get("attn_logit_soft_cap").ok().and_then(|v| v.parse().ok()).filter(|&c: &f32| c > 0.0);
        let final_logit_soft_cap = get("final_logit_soft_cap").ok().and_then(|v| v.parse().ok()).filter(|&c: &f32| c > 0.0);
        let rope_scaling = get("rope_scaling").ok().and_then(|v| {
            if v == "none" || v.is_empty() {
                None
            } else if let Some(rest) = v.strip_prefix("linear:") {
                rest.parse::<f32>().ok().map(tl_nn::RopeScaling::linear)
            } else if let Some(rest) = v.strip_prefix("yarn:") {
                let parts: Vec<&str> = rest.split(':').collect();
                if parts.len() == 2 {
                    let factor = parts[0].parse::<f32>().ok()?;
                    let orig = parts[1].parse::<usize>().ok()?;
                    Some(tl_nn::RopeScaling::yarn(factor, orig))
                } else if parts.len() == 5 {
                    let factor = parts[0].parse::<f32>().ok()?;
                    let orig = parts[1].parse::<usize>().ok()?;
                    let fast = parts[2].parse::<f32>().ok()?;
                    let slow = parts[3].parse::<f32>().ok()?;
                    let mscale = parts[4].parse::<f32>().ok()?;
                    Some(tl_nn::RopeScaling::yarn_with_params(factor, orig, fast, slow, mscale))
                } else {
                    None
                }
            } else {
                None
            }
        });
        Ok(Config {
            vocab_size: int("vocab_size")?,
            d_model: int("d_model")?,
            n_layers: int("n_layers")?,
            n_heads,
            n_kv_heads,
            d_ff: int("d_ff")?,
            max_seq_len: int("max_seq_len")?,
            rope_base: float("rope_base")?,
            norm_eps: float("norm_eps")?,
            // в старых файлах ключа нет: модели без копирующей головы
            copy_head: get("copy_head").map_or(Ok(false), |v| match v {
                "0" => Ok(false),
                "1" => Ok(true),
                _ => Err(bad("bad 'copy_head'")),
            })?,
            qkv_bias,
            attn_logit_soft_cap,
            final_logit_soft_cap,
            rope_scaling,
        })
    }
}

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub(crate) fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

pub(crate) fn read_string(r: &mut impl Read, max: usize) -> Result<String, CheckpointError> {
    let len = read_u32(r)? as usize;
    if len > max {
        return Err(bad(format!("string of {len} bytes is too long")));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| bad("string is not UTF-8"))
}

pub(crate) fn read_header(r: &mut impl Read) -> Result<(Config, u32), CheckpointError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(bad("not a tinyllm checkpoint"));
    }
    let version = read_u32(r)?;
    if version != VERSION && version != VERSION_Q8 && version != VERSION_Q4 && version != VERSION_Q3 && version != VERSION_MIXED {
        return Err(bad(format!("unsupported version {version}")));
    }
    let cfg = Config::from_header(&read_string(r, 1 << 16)?)?;
    Ok((cfg, version))
}

impl Model {
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION)?;
        let header = self.cfg.to_header();
        write_u32(&mut w, header.len() as u32)?;
        w.write_all(header.as_bytes())?;

        let params = self.named_parameters();
        write_u32(&mut w, params.len() as u32)?;
        for (name, t) in &params {
            write_u32(&mut w, name.len() as u32)?;
            w.write_all(name.as_bytes())?;
            write_u32(&mut w, t.ndim() as u32)?;
            for &d in t.shape() {
                write_u32(&mut w, d as u32)?;
            }
            for v in t.data().iter() {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Сохраняет модель в квантованном формате Q8_0 (сжатие весов ~3.5x).
    pub fn save_quantized(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION_Q8)?;
        let mut header = self.cfg.to_header();
        header.push_str("quant=q8_0\n");
        write_u32(&mut w, header.len() as u32)?;
        w.write_all(header.as_bytes())?;

        let params = self.named_parameters();
        write_u32(&mut w, params.len() as u32)?;
        for (name, t) in &params {
            write_u32(&mut w, name.len() as u32)?;
            w.write_all(name.as_bytes())?;
            write_u32(&mut w, t.ndim() as u32)?;
            for &d in t.shape() {
                write_u32(&mut w, d as u32)?;
            }
            let data = t.data();
            // Квантуются 2D+ матрицы весов; 1D векторы (нормы, смещения) и CopyHead остаются в точном FP32
            if t.ndim() > 1 && !name.starts_with("copy.") && data.len() >= tl_tensor::Q8_BLOCK_SIZE && data.len().is_multiple_of(tl_tensor::Q8_BLOCK_SIZE) {
                // тип 1: Q8_0
                write_u32(&mut w, 1)?;
                let num_blocks = data.len() / tl_tensor::Q8_BLOCK_SIZE;
                let mut blocks = vec![tl_tensor::BlockQ8::default(); num_blocks];
                tl_tensor::quantize_q8(&data, &mut blocks);
                let mut qs_u8 = [0u8; tl_tensor::Q8_BLOCK_SIZE];
                for b in &blocks {
                    w.write_all(&b.d.to_le_bytes())?;
                    for (slot, &val) in qs_u8.iter_mut().zip(b.qs.iter()) {
                        *slot = val as u8;
                    }
                    w.write_all(&qs_u8)?;
                }
            } else {
                // тип 0: FP32
                write_u32(&mut w, 0)?;
                for v in data.iter() {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Сохраняет модель в ультракомпактном квантованном формате Q4_0 (сжатие весов ~6.4x).
    pub fn save_quantized_q4(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION_Q4)?;
        let mut header = self.cfg.to_header();
        header.push_str("quant=q4_0\n");
        write_u32(&mut w, header.len() as u32)?;
        w.write_all(header.as_bytes())?;

        let params = self.named_parameters();
        write_u32(&mut w, params.len() as u32)?;
        for (name, t) in &params {
            write_u32(&mut w, name.len() as u32)?;
            w.write_all(name.as_bytes())?;
            write_u32(&mut w, t.ndim() as u32)?;
            for &d in t.shape() {
                write_u32(&mut w, d as u32)?;
            }
            let data = t.data();
            let is_matrix = t.ndim() > 1 && name != "tok_emb" && !name.starts_with("copy.");
            if is_matrix && data.len() >= tl_tensor::Q4_BLOCK_SIZE && t.shape()[0].is_multiple_of(tl_tensor::Q4_BLOCK_SIZE) {
                // тип 2: Q4_0
                write_u32(&mut w, 2)?;
                let qmat = tl_tensor::QuantizedMatrixQ4::from_f32(t.shape()[0], t.shape()[1], &data);
                let byte_len = qmat.blocks.len() * std::mem::size_of::<tl_tensor::BlockQ4>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(qmat.blocks.as_ptr() as *const u8, byte_len)
                };
                w.write_all(byte_slice)?;
            } else {
                // тип 0: FP32
                write_u32(&mut w, 0)?;
                for v in data.iter() {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Сохраняет модель в ультракомпактном формате Q3_K (3.5 бита/вес, модель 1.5B весит ~640 МБ).
    pub fn save_quantized_q3(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION_Q3)?;
        let mut header = self.cfg.to_header();
        header.push_str("quant=q3_k\n");
        write_u32(&mut w, header.len() as u32)?;
        w.write_all(header.as_bytes())?;

        let params = self.named_parameters();
        write_u32(&mut w, params.len() as u32)?;
        for (name, t) in &params {
            write_u32(&mut w, name.len() as u32)?;
            w.write_all(name.as_bytes())?;
            write_u32(&mut w, t.ndim() as u32)?;
            for &d in t.shape() {
                write_u32(&mut w, d as u32)?;
            }
            let data = t.data();
            let is_matrix = t.ndim() > 1 && name != "tok_emb" && !name.starts_with("copy.");
            if is_matrix && data.len() >= tl_tensor::QK_K && t.shape()[0].is_multiple_of(tl_tensor::QK_K) {
                write_u32(&mut w, 4)?;
                let qmat = tl_tensor::QuantizedMatrixQ3_K::from_f32(t.shape()[0], t.shape()[1], &data);
                let byte_len = qmat.blocks.len() * std::mem::size_of::<tl_tensor::BlockQ3_K>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(qmat.blocks.as_ptr() as *const u8, byte_len)
                };
                w.write_all(byte_slice)?;
            } else {
                write_u32(&mut w, 0)?;
                for v in data.iter() {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Сохраняет модель в гибридном формате Mixed-Precision:
    /// Внимание (Attention wq, wk, wv, wo) квантуется в Q4_0 для максимальной точности синтаксиса,
    /// а огромные слои FFN (gate, up, down — 75% всех весов) квантуются в Q3_K (3.5 бита).
    /// Результат: размер ~710 МБ, качество практически неотличимо от полного FP32.
    pub fn save_quantized_mixed(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION_MIXED)?;
        let mut header = self.cfg.to_header();
        header.push_str("quant=mixed_q4_q3\n");
        write_u32(&mut w, header.len() as u32)?;
        w.write_all(header.as_bytes())?;

        let params = self.named_parameters();
        write_u32(&mut w, params.len() as u32)?;
        for (name, t) in &params {
            write_u32(&mut w, name.len() as u32)?;
            w.write_all(name.as_bytes())?;
            write_u32(&mut w, t.ndim() as u32)?;
            for &d in t.shape() {
                write_u32(&mut w, d as u32)?;
            }
            let data = t.data();
            let is_matrix = t.ndim() > 1 && name != "tok_emb" && !name.starts_with("copy.");
            let is_ffn = name.contains(".ffn.") || name.contains(".w1.") || name.contains(".w2.") || name.contains(".w3.");

            if is_matrix && is_ffn && t.shape()[0].is_multiple_of(tl_tensor::QK_K) {
                write_u32(&mut w, 4)?;
                let qmat = tl_tensor::QuantizedMatrixQ3_K::from_f32(t.shape()[0], t.shape()[1], &data);
                let byte_len = qmat.blocks.len() * std::mem::size_of::<tl_tensor::BlockQ3_K>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(qmat.blocks.as_ptr() as *const u8, byte_len)
                };
                w.write_all(byte_slice)?;
            } else if is_matrix && t.shape()[0].is_multiple_of(tl_tensor::Q4_BLOCK_SIZE) {
                write_u32(&mut w, 2)?;
                let qmat = tl_tensor::QuantizedMatrixQ4::from_f32(t.shape()[0], t.shape()[1], &data);
                let byte_len = qmat.blocks.len() * std::mem::size_of::<tl_tensor::BlockQ4>();
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(qmat.blocks.as_ptr() as *const u8, byte_len)
                };
                w.write_all(byte_slice)?;
            } else {
                write_u32(&mut w, 0)?;
                for v in data.iter() {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Только конфиг из заголовка, без загрузки весов (для списков моделей).
    pub fn read_config(path: impl AsRef<Path>) -> Result<Config, CheckpointError> {
        read_header(&mut BufReader::new(File::open(path)?)).map(|(cfg, _)| cfg)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Model, CheckpointError> {
        let mut r = BufReader::new(File::open(path)?);
        let (cfg, version) = read_header(&mut r)?;

        // создаём модель нужной формы, затем заменяем веса загруженными
        let model = Model::new(cfg, &mut Rng::new(0));
        let params = model.named_parameters();
        let n = read_u32(&mut r)? as usize;
        if n != params.len() {
            return Err(bad(format!("expected {} tensors, found {n}", params.len())));
        }
        for (name, t) in &params {
            let got = read_string(&mut r, 1024)?;
            if &got != name {
                return Err(bad(format!("expected tensor '{name}', found '{got}'")));
            }
            let ndim = read_u32(&mut r)? as usize;
            let shape = (0..ndim).map(|_| read_u32(&mut r).map(|d| d as usize)).collect::<io::Result<Vec<_>>>()?;
            if shape != t.shape() {
                return Err(bad(format!("'{name}': shape {shape:?}, expected {:?}", t.shape())));
            }
            if version == VERSION_Q8 || version == VERSION_Q4 || version == VERSION_Q3 || version == VERSION_MIXED {
                let dtype = read_u32(&mut r)?;
                if dtype == 1 {
                    let num_blocks = t.numel() / tl_tensor::Q8_BLOCK_SIZE;
                    let mut blocks = vec![tl_tensor::BlockQ8::default(); num_blocks];
                    let mut b_buf = [0u8; 4 + tl_tensor::Q8_BLOCK_SIZE];
                    for b in &mut blocks {
                        r.read_exact(&mut b_buf)?;
                        b.d = f32::from_le_bytes([b_buf[0], b_buf[1], b_buf[2], b_buf[3]]);
                        for j in 0..tl_tensor::Q8_BLOCK_SIZE {
                            b.qs[j] = b_buf[4 + j] as i8;
                        }
                    }
                    let mut floats = vec![0.0f32; t.numel()];
                    tl_tensor::dequantize_q8(&blocks, &mut floats);
                    t.set_data(floats);
                } else if dtype == 2 {
                    let num_blocks = t.numel() / tl_tensor::Q4_BLOCK_SIZE;
                    let mut blocks = vec![tl_tensor::BlockQ4::default(); num_blocks];
                    let byte_len = num_blocks * std::mem::size_of::<tl_tensor::BlockQ4>();
                    let byte_slice = unsafe {
                        std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, byte_len)
                    };
                    r.read_exact(byte_slice)?;
                    if shape.len() >= 2 && shape[0] * shape[1] == t.numel() {
                        let qmat = tl_tensor::QuantizedMatrixQ4 { in_features: shape[0], out_features: shape[1], blocks };
                        t.set_data(qmat.to_f32());
                    } else {
                        let mut floats = vec![0.0f32; t.numel()];
                        tl_tensor::dequantize_q4(&blocks, &mut floats);
                        t.set_data(floats);
                    }
                } else if dtype == 4 {
                    let num_blocks = t.numel() / tl_tensor::QK_K;
                    let mut blocks = vec![tl_tensor::BlockQ3_K::default(); num_blocks];
                    let byte_len = num_blocks * std::mem::size_of::<tl_tensor::BlockQ3_K>();
                    let byte_slice = unsafe {
                        std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, byte_len)
                    };
                    r.read_exact(byte_slice)?;
                    if shape.len() >= 2 && shape[0] * shape[1] == t.numel() {
                        let qmat = tl_tensor::QuantizedMatrixQ3_K { in_features: shape[0], out_features: shape[1], blocks };
                        t.set_data(qmat.to_f32());
                    } else {
                        let mut floats = vec![0.0f32; t.numel()];
                        tl_tensor::dequantize_q3_k(&blocks, &mut floats);
                        t.set_data(floats);
                    }
                } else if dtype == 0 {
                    let mut bytes = vec![0u8; t.numel() * 4];
                    r.read_exact(&mut bytes)?;
                    t.set_data(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect());
                } else {
                    return Err(bad(format!("unknown dtype {dtype} for tensor '{name}'")));
                }
            } else {
                let mut bytes = vec![0u8; t.numel() * 4];
                r.read_exact(&mut bytes)?;
                t.set_data(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect());
            }
        }
        let model = model.with_precomputed_model_id();
        Ok(model)
    }
}

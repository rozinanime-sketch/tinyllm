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
        format!(
            "vocab_size={}\nd_model={}\nn_layers={}\nn_heads={}\nd_ff={}\nmax_seq_len={}\nrope_base={}\nnorm_eps={}\ncopy_head={}\n",
            self.vocab_size,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.d_ff,
            self.max_seq_len,
            self.rope_base,
            self.norm_eps,
            self.copy_head as u8
        )
    }

    fn from_header(text: &str) -> Result<Config, CheckpointError> {
        let get = |key: &str| -> Result<&str, CheckpointError> {
            text.lines()
                .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
                .ok_or_else(|| bad(format!("missing '{key}' in header")))
        };
        let int = |key: &str| get(key)?.parse::<usize>().map_err(|_| bad(format!("bad '{key}'")));
        let float = |key: &str| get(key)?.parse::<f32>().map_err(|_| bad(format!("bad '{key}'")));
        Ok(Config {
            vocab_size: int("vocab_size")?,
            d_model: int("d_model")?,
            n_layers: int("n_layers")?,
            n_heads: int("n_heads")?,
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
        })
    }
}

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_string(r: &mut impl Read, max: usize) -> Result<String, CheckpointError> {
    let len = read_u32(r)? as usize;
    if len > max {
        return Err(bad(format!("string of {len} bytes is too long")));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| bad("string is not UTF-8"))
}

fn read_header(r: &mut impl Read) -> Result<Config, CheckpointError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(bad("not a tinyllm checkpoint"));
    }
    let version = read_u32(r)?;
    if version != VERSION {
        return Err(bad(format!("unsupported version {version}")));
    }
    Config::from_header(&read_string(r, 1 << 16)?)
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

    /// Только конфиг из заголовка, без загрузки весов (для списков моделей).
    pub fn read_config(path: impl AsRef<Path>) -> Result<Config, CheckpointError> {
        read_header(&mut BufReader::new(File::open(path)?))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Model, CheckpointError> {
        let mut r = BufReader::new(File::open(path)?);
        let cfg = read_header(&mut r)?;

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
            let mut bytes = vec![0u8; t.numel() * 4];
            r.read_exact(&mut bytes)?;
            t.set_data(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
        }
        Ok(model)
    }
}

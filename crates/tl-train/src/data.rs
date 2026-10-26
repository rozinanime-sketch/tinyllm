//! Токенизированный корпус: подготовка, хранение и нарезка на батчи.
//!
//! Формат файла (little-endian): b"TLDS", u32 версия, u32 размер словаря,
//! u64 число токенов, затем токены как u16 (словари до 65536 токенов).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use tl_tensor::Rng;
use tl_tokenizer::Tokenizer;

use crate::Result;

const MAGIC: &[u8; 4] = b"TLDS";
const VERSION: u32 = 1;
const EOT: &str = "<|endoftext|>";

/// Каждый `VAL_EVERY`-й документ идёт в валидацию: модель его не видит при обучении.
const VAL_EVERY: usize = 20;

pub struct TokenData {
    pub vocab_size: usize,
    pub tokens: Vec<u16>,
}

impl TokenData {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(self.vocab_size as u32).to_le_bytes())?;
        w.write_all(&(self.tokens.len() as u64).to_le_bytes())?;
        for t in &self.tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        w.flush()?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<TokenData> {
        let path = path.as_ref();
        let mut r = BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let mut head = [0u8; 20];
        r.read_exact(&mut head)?;
        if &head[..4] != MAGIC {
            return Err(format!("{}: not a token data file", path.display()).into());
        }
        let version = u32::from_le_bytes(head[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(format!("{}: unsupported version {version}", path.display()).into());
        }
        let vocab_size = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
        let n = u64::from_le_bytes(head[12..20].try_into().unwrap()) as usize;
        let mut bytes = vec![0u8; n * 2];
        r.read_exact(&mut bytes)?;
        let tokens = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        Ok(TokenData { vocab_size, tokens })
    }

    /// Случайный батч: `batch` окон длины `seq_len`. Цели — те же окна, сдвинутые на один токен.
    pub fn sample_batch(&self, batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
        assert!(self.len() > seq_len, "dataset of {} tokens is too short for seq_len {seq_len}", self.len());
        let mut ids = Vec::with_capacity(batch * seq_len);
        let mut targets = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let start = rng.gen_range(self.len() - seq_len);
            let window = &self.tokens[start..start + seq_len + 1];
            ids.extend(window[..seq_len].iter().map(|&t| t as usize));
            targets.extend(window[1..].iter().map(|&t| t as usize));
        }
        (ids, targets)
    }
}

/// Батч для шага обучения: `batch` последовательностей одной длины подряд.
pub struct Batch {
    pub ids: Vec<usize>,
    /// Цель для каждой позиции; `tl_tensor::IGNORE` — позиция не учитывается.
    pub targets: Vec<usize>,
    pub batch: usize,
}

/// Источник батчей для цикла обучения: окна корпуса или примеры «вопрос — ответ».
pub trait Batches {
    fn sample(&self, batch: usize, rng: &mut Rng) -> Batch;
    /// Короткое описание для лога: «8262613 tokens», «14280 examples».
    fn describe(&self) -> String;
}

/// Случайные окна длины `seq_len` из корпуса (предобучение).
pub struct Windows<'a> {
    pub data: &'a TokenData,
    pub seq_len: usize,
}

impl Batches for Windows<'_> {
    fn sample(&self, batch: usize, rng: &mut Rng) -> Batch {
        let (ids, targets) = self.data.sample_batch(batch, self.seq_len, rng);
        Batch { ids, targets, batch }
    }

    fn describe(&self) -> String {
        format!("{} tokens", self.data.len())
    }
}

/// Токенизирует корпус (документы разделены `<|endoftext|>`) и делит на train и val.
/// После каждого документа ставится токен `<|endoftext|>`, чтобы модель училась, где текст кончается.
pub fn prepare(corpus: &str, tok: &Tokenizer) -> Result<(TokenData, TokenData)> {
    if tok.vocab_size() > u16::MAX as usize + 1 {
        return Err(format!("vocab of {} tokens does not fit into u16", tok.vocab_size()).into());
    }
    let eot = tok.special_id(EOT).ok_or("tokenizer has no <|endoftext|> token")? as u16;
    let mut train = Vec::new();
    let mut val = Vec::new();
    let docs = corpus.split(EOT).map(str::trim).filter(|d| !d.is_empty());
    for (i, doc) in docs.enumerate() {
        let dst = if i % VAL_EVERY == VAL_EVERY - 1 { &mut val } else { &mut train };
        dst.extend(tok.encode(doc).into_iter().map(|t| t as u16));
        dst.push(eot);
    }
    let vocab_size = tok.vocab_size();
    Ok((TokenData { vocab_size, tokens: train }, TokenData { vocab_size, tokens: val }))
}

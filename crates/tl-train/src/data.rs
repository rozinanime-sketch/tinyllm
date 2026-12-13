//! Токенизированный корпус: подготовка, хранение и нарезка на батчи.
//!
//! Формат файла (little-endian): b"TLDS", u32 версия, u32 размер словаря,
//! u64 число токенов, затем токены как u16 (словари до 65536 токенов).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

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
        let tokens = bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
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
pub trait Batches: Send + Sync {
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

/// Случайные окна из корпуса с разделяемым владением (`Arc<TokenData>`),
/// пригодные для асинхронного фонового префетчинга в отдельном потоке.
pub struct ArcWindows {
    pub data: Arc<TokenData>,
    pub seq_len: usize,
}

impl ArcWindows {
    pub fn new(data: Arc<TokenData>, seq_len: usize) -> Self {
        ArcWindows { data, seq_len }
    }

    /// Запускает фоновый асинхронный генератор батчей в отдельном потоке.
    pub fn prefetch(self, batch_size: usize, capacity: usize, seed: u64) -> PrefetchBatches {
        PrefetchBatches::new(self, batch_size, capacity, seed)
    }
}

impl Batches for ArcWindows {
    fn sample(&self, batch: usize, rng: &mut Rng) -> Batch {
        let (ids, targets) = self.data.sample_batch(batch, self.seq_len, rng);
        Batch { ids, targets, batch }
    }

    fn describe(&self) -> String {
        format!("{} tokens", self.data.len())
    }
}

/// Асинхронный конвейер подготовки батчей: генерирует батчи в фоновом потоке
/// и передаёт их в очередь через ограниченный канал.
///
/// Устраняет задержки на выборку, аллокацию и нарезку токенов в основном цикле обучения,
/// позволяя GPU или CPU непрерывно выполнять прямой и обратный проходы без простоев.
pub struct PrefetchBatches {
    receiver: Mutex<Receiver<Batch>>,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    describe: String,
}

impl PrefetchBatches {
    /// Создаёт асинхронный префетчер для любого источника батчей.
    /// `capacity` — глубина очереди готовых батчей (обычно 2..4).
    pub fn new<B: Batches + 'static>(
        source: B,
        batch_size: usize,
        capacity: usize,
        seed: u64,
    ) -> Self {
        let describe = source.describe();
        let shutdown = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = sync_channel(capacity.max(1));
        let shutdown_clone = shutdown.clone();

        let worker = std::thread::Builder::new()
            .name("tl-batch-prefetch".into())
            .spawn(move || {
                let mut rng = Rng::new(seed);
                while !shutdown_clone.load(Ordering::Relaxed) {
                    let batch = source.sample(batch_size, &mut rng);
                    if sender.send(batch).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn prefetch thread");

        PrefetchBatches {
            receiver: Mutex::new(receiver),
            shutdown,
            worker: Some(worker),
            describe,
        }
    }
}

impl Batches for PrefetchBatches {
    fn sample(&self, _batch: usize, _rng: &mut Rng) -> Batch {
        self.receiver
            .lock()
            .expect("mutex poisoned")
            .recv()
            .expect("prefetch thread stopped unexpectedly")
    }

    fn describe(&self) -> String {
        format!("prefetched ({})", self.describe)
    }
}

impl Drop for PrefetchBatches {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Ok(rx) = self.receiver.lock() {
            while rx.try_recv().is_ok() {}
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Задача на копирование: случайный кусок корпуса и сразу он же ещё раз.
/// Второй раз предсказать можно, только найдя первый в контексте, — так растут
/// головы копирования (induction heads, Olsson и др., 2022). Текст настоящий, ничего не выдумано.
pub struct CopyTask<'a> {
    pub data: &'a TokenData,
    pub seq_len: usize,
}

impl Batches for CopyTask<'_> {
    fn sample(&self, batch: usize, rng: &mut Rng) -> Batch {
        let mut ids = Vec::with_capacity(batch * self.seq_len);
        let mut targets = Vec::with_capacity(batch * self.seq_len);
        for _ in 0..batch {
            // Кусок от 8 токенов до половины окна; повтор идёт сразу за ним, сколько влезет.
            // Короткое окно (< 14) или короткие данные не должны давать вычитание через ноль.
            let half = self.seq_len / 2;
            let span = if half > 8 { 8 + rng.gen_range(half - 7) } else { 8 };
            let span = span.min(self.data.len().saturating_sub(1)).max(1);
            let start = rng.gen_range(self.data.len() - span + 1);
            let piece = &self.data.tokens[start..start + span];
            let full: Vec<usize> = piece.iter().cycle().take(self.seq_len + 1).map(|&t| t as usize).collect();
            ids.extend(&full[..self.seq_len]);
            targets.extend(&full[1..]);
        }
        Batch { ids, targets, batch }
    }

    fn describe(&self) -> String {
        "copy task".into()
    }
}

/// Смесь источников: каждая строка батча берётся из случайного источника с его весом
/// и дополняется до `seq_len` токеном `pad` (позиции дополнения не учитываются в loss).
pub struct Mix<'a> {
    pub parts: Vec<(&'a dyn Batches, f32)>,
    pub seq_len: usize,
    pub pad: usize,
}

impl Batches for Mix<'_> {
    fn sample(&self, batch: usize, rng: &mut Rng) -> Batch {
        let total: f32 = self.parts.iter().map(|(_, w)| w).sum();
        let mut ids = Vec::with_capacity(batch * self.seq_len);
        let mut targets = Vec::with_capacity(batch * self.seq_len);
        for _ in 0..batch {
            let mut r = rng.next_f32() * total;
            let part = self.parts.iter().find(|(_, w)| {
                r -= w;
                r < 0.0
            });
            let src = part.unwrap_or(&self.parts[self.parts.len() - 1]).0;
            let row = src.sample(1, rng);
            assert!(row.ids.len() <= self.seq_len, "row of {} tokens exceeds seq_len {}", row.ids.len(), self.seq_len);
            let pad = self.seq_len - row.ids.len();
            ids.extend(row.ids.into_iter().chain(std::iter::repeat_n(self.pad, pad)));
            targets.extend(row.targets.into_iter().chain(std::iter::repeat_n(tl_tensor::IGNORE, pad)));
        }
        Batch { ids, targets, batch }
    }

    fn describe(&self) -> String {
        let total: f32 = self.parts.iter().map(|(_, w)| w).sum();
        let parts: Vec<String> =
            self.parts.iter().map(|(b, w)| format!("{:.0}% {}", 100.0 * w / total, b.describe())).collect();
        parts.join(" + ")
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

#[cfg(test)]
mod tests {
    use super::*;
    use tl_tensor::IGNORE;

    fn corpus() -> TokenData {
        TokenData { vocab_size: 100, tokens: (0..500).map(|i| (i % 97) as u16).collect() }
    }

    #[test]
    fn copy_task_repeats_the_piece() {
        let data = corpus();
        let task = CopyTask { data: &data, seq_len: 32 };
        let b = task.sample(4, &mut Rng::new(1));
        assert_eq!((b.ids.len(), b.targets.len()), (128, 128));
        for row in 0..4 {
            let ids = &b.ids[row * 32..(row + 1) * 32];
            let targets = &b.targets[row * 32..(row + 1) * 32];
            assert_eq!(&ids[1..], &targets[..31]);
            // кусок длины span: ids[i + span] == ids[i]
            let span = (8..=16).find(|&s| (0..32 - s).all(|i| ids[i + s] == ids[i])).expect("no repeat");
            assert!(ids[..span].windows(2).all(|w| (w[0] + 1) % 97 == w[1]));
        }
    }

    #[test]
    fn mix_pads_short_rows() {
        struct Short;
        impl Batches for Short {
            fn sample(&self, batch: usize, _: &mut Rng) -> Batch {
                Batch { ids: vec![7; 3 * batch], targets: vec![8; 3 * batch], batch }
            }
            fn describe(&self) -> String {
                "short".into()
            }
        }
        let data = corpus();
        let windows = Windows { data: &data, seq_len: 6 };
        let mix = Mix { parts: vec![(&windows, 1.0), (&Short, 1.0)], seq_len: 6, pad: 0 };
        let b = mix.sample(40, &mut Rng::new(2));
        assert_eq!(b.ids.len(), 240);
        let short_rows = (0..40).filter(|r| b.ids[r * 6] == 7).count();
        assert!((10..30).contains(&short_rows), "{short_rows} short rows of 40");
        for r in (0..40).filter(|r| b.ids[r * 6] == 7) {
            assert_eq!(&b.ids[r * 6..r * 6 + 6], &[7, 7, 7, 0, 0, 0]);
            assert_eq!(&b.targets[r * 6 + 3..r * 6 + 6], &[IGNORE; 3]);
        }
        assert_eq!(mix.describe(), "50% 500 tokens + 50% short");
    }

    #[test]
    fn prefetch_batches_generates_samples_and_shuts_down_cleanly() {
        let data = Arc::new(corpus());
        let arc_windows = ArcWindows::new(data, 16);
        let prefetcher = arc_windows.prefetch(4, 2, 42);

        // Получаем несколько батчей
        for _ in 0..5 {
            let b = prefetcher.sample(4, &mut Rng::new(0));
            assert_eq!(b.batch, 4);
            assert_eq!(b.ids.len(), 4 * 16);
            assert_eq!(b.targets.len(), 4 * 16);
            assert_eq!(b.ids.len(), b.targets.len());
        }

        assert!(prefetcher.describe().starts_with("prefetched ("));

        // При выходе из области видимости prefetcher должен корректно остановить поток и сбросить очередь
        drop(prefetcher);
    }
}

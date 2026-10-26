//! tl-tokenizer: byte-level BPE-токенизатор (как в GPT-2 и Llama), без зависимостей.
//!
//! Нумерация токенов:
//! - `0..256` — отдельные байты, поэтому закодировать можно любой текст;
//! - `256..256+merges` — токены, полученные слияниями при обучении;
//! - дальше — спецтокены (`<|endoftext|>` и т. п.), которые никогда не появляются из обычного текста.
//!
//! ```
//! use tl_tokenizer::Tokenizer;
//! let tok = Tokenizer::train("the cat and the hat and the bat", 270, &["<|endoftext|>"], false);
//! let ids = tok.encode("the cat<|endoftext|>");
//! assert_eq!(tok.decode(&ids), "the cat<|endoftext|>");
//! ```

mod pretok;
mod train;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

pub use pretok::pretokenize;

/// Спецтокены, которые резервируем сразу: разделитель документов, роли чата и контекст для RAG.
pub const DEFAULT_SPECIALS: &[&str] =
    &["<|endoftext|>", "<|user|>", "<|assistant|>", "<|context|>"];

const MAGIC: &str = "tinyllm-bpe 1";

pub struct Tokenizer {
    /// merges[r] = (a, b): пара, слитая на шаге r в токен 256 + r.
    merges: Vec<(u32, u32)>,
    ranks: HashMap<(u32, u32), u32>,
    specials: Vec<String>,
    /// Байты каждого токена (у спецтокенов — их текст).
    vocab: Vec<Vec<u8>>,
}

impl Tokenizer {
    pub fn from_merges(merges: Vec<(u32, u32)>, specials: &[&str]) -> Tokenizer {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for (r, &(a, b)) in merges.iter().enumerate() {
            assert!(
                (a as usize) < vocab.len() && (b as usize) < vocab.len(),
                "merge {r} refers to unknown tokens ({a}, {b})"
            );
            let mut bytes = vocab[a as usize].clone();
            bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(bytes);
        }
        vocab.extend(specials.iter().map(|s| s.as_bytes().to_vec()));
        let ranks = merges.iter().enumerate().map(|(r, &p)| (p, r as u32)).collect();
        Tokenizer { merges, ranks, specials: specials.iter().map(|s| s.to_string()).collect(), vocab }
    }

    /// Обучает словарь размера `vocab_size` (включая 256 байтов и спецтокены).
    pub fn train(text: &str, vocab_size: usize, specials: &[&str], verbose: bool) -> Tokenizer {
        let n_merges = vocab_size
            .checked_sub(256 + specials.len())
            .expect("vocab_size must cover 256 bytes and the special tokens");
        // спецтокены в обучающем тексте не должны влиять на слияния
        let mut pieces = vec![text];
        for sp in specials {
            pieces = pieces.iter().flat_map(|p| p.split(sp)).collect();
        }
        let merges = train::learn_merges(&pieces, n_merges, verbose);
        Tokenizer::from_merges(merges, specials)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Id спецтокена по его тексту, например `special_id("<|endoftext|>")`.
    pub fn special_id(&self, s: &str) -> Option<u32> {
        let i = self.specials.iter().position(|x| x == s)?;
        Some((256 + self.merges.len() + i) as u32)
    }

    pub fn is_special(&self, id: u32) -> bool {
        id as usize >= 256 + self.merges.len()
    }

    /// Байты токена. У слияний это может быть половина UTF-8-символа, поэтому не String.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        &self.vocab[id as usize]
    }

    /// Кодирует текст. Спецтокены, встретившиеся в тексте, становятся одним токеном.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        let mut rest = text;
        loop {
            // ближайший спецтокен в оставшемся тексте
            let next = self
                .specials
                .iter()
                .enumerate()
                .filter_map(|(i, s)| rest.find(s.as_str()).map(|pos| (pos, i, s.len())))
                .min_by_key(|&(pos, i, _)| (pos, i));
            let (plain, after) = match next {
                Some((pos, _, _)) => (&rest[..pos], Some(&rest[pos..])),
                None => (rest, None),
            };
            for word in pretokenize(plain) {
                let ids = cache.entry(word).or_insert_with(|| self.encode_word(word.as_bytes()));
                out.extend_from_slice(ids);
            }
            match (next, after) {
                (Some((_, i, len)), Some(after)) => {
                    out.push((256 + self.merges.len() + i) as u32);
                    rest = &after[len..];
                }
                _ => return out,
            }
        }
    }

    /// BPE внутри одного слова: раз за разом сливаем пару с самым ранним номером слияния.
    fn encode_word(&self, bytes: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        while ids.len() >= 2 {
            let best = ids
                .windows(2)
                .filter_map(|w| self.ranks.get(&(w[0], w[1])).copied())
                .min();
            let Some(rank) = best else { break };
            ids = train::merge_pair(&ids, self.merges[rank as usize], 256 + rank);
        }
        ids
    }

    /// Собирает текст обратно. Некорректный UTF-8 (обрезанный символ) заменяется на «�».
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id).iter().copied()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    // ---------- сохранение ----------

    /// Текстовый формат: заголовок, спецтокены, затем по паре id на строку.
    pub fn to_text(&self) -> String {
        let mut s = format!("{MAGIC}\nspecials {}\n", self.specials.len());
        for sp in &self.specials {
            s.push_str(sp);
            s.push('\n');
        }
        let _ = writeln!(s, "merges {}", self.merges.len());
        for (a, b) in &self.merges {
            let _ = writeln!(s, "{a} {b}");
        }
        s
    }

    pub fn from_text(text: &str) -> Result<Tokenizer, String> {
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) {
            return Err(format!("not a tokenizer file (expected '{MAGIC}' header)"));
        }
        let count = |line: Option<&str>, key: &str| -> Result<usize, String> {
            line.and_then(|l| l.strip_prefix(key))
                .and_then(|n| n.trim().parse().ok())
                .ok_or_else(|| format!("expected '{key} <count>' line"))
        };
        let n_specials = count(lines.next(), "specials ")?;
        let specials: Vec<&str> = lines.by_ref().take(n_specials).collect();
        let n_merges = count(lines.next(), "merges ")?;
        let mut merges = Vec::with_capacity(n_merges);
        for (i, line) in lines.take(n_merges).enumerate() {
            let pair = line
                .split_once(' ')
                .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .ok_or_else(|| format!("bad merge line {i}: '{line}'"))?;
            merges.push(pair);
        }
        if merges.len() != n_merges || specials.len() != n_specials {
            return Err("tokenizer file is truncated".into());
        }
        Ok(Tokenizer::from_merges(merges, &specials))
    }

    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_text())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Tokenizer, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Tokenizer::from_text(&text)
    }
}

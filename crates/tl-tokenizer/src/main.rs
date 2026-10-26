//! CLI токенизатора.
//!
//!   tl-tokenizer train <корпус.txt> <out.bpe> [размер словаря, по умолчанию 4096]
//!   tl-tokenizer encode <tok.bpe> <текст...>
//!   tl-tokenizer stats <tok.bpe> <файл.txt>

use std::process::ExitCode;
use std::time::Instant;

use tl_tokenizer::{Tokenizer, DEFAULT_SPECIALS};

const USAGE: &str = "usage:
  tl-tokenizer train <corpus.txt> <out.bpe> [vocab_size=4096]
  tl-tokenizer encode <tok.bpe> <text...>
  tl-tokenizer stats <tok.bpe> <file.txt>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args.iter().map(String::as_str).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[&str]) -> Result<(), String> {
    match args {
        ["train", corpus, out, rest @ ..] if rest.len() <= 1 => {
            let vocab: usize = match rest.first() {
                Some(v) => v.parse().map_err(|_| format!("bad vocab size '{v}'"))?,
                None => 4096,
            };
            let text = read(corpus)?;
            let t0 = Instant::now();
            let tok = Tokenizer::train(&text, vocab, DEFAULT_SPECIALS, true);
            tok.save(out).map_err(|e| format!("{out}: {e}"))?;
            println!(
                "trained {} merges (vocab {}) in {:.1}s -> {out}",
                tok.num_merges(),
                tok.vocab_size(),
                t0.elapsed().as_secs_f32()
            );
        }
        ["encode", path, text @ ..] if !text.is_empty() => {
            let tok = Tokenizer::load(path)?;
            let ids = tok.encode(&text.join(" "));
            let pieces: Vec<String> = ids.iter().map(|&id| show(&tok, id)).collect();
            println!("{} tokens: {}", ids.len(), pieces.join(" "));
            println!("ids: {ids:?}");
        }
        ["stats", path, file] => {
            let tok = Tokenizer::load(path)?;
            let text = read(file)?;
            let t0 = Instant::now();
            let ids = tok.encode(&text);
            let secs = t0.elapsed().as_secs_f32();
            let words = text.split_whitespace().count();
            println!("bytes:          {}", text.len());
            println!("tokens:         {}", ids.len());
            println!("bytes/token:    {:.2}", text.len() as f32 / ids.len().max(1) as f32);
            println!("tokens/word:    {:.2}", ids.len() as f32 / words.max(1) as f32);
            println!("encode speed:   {:.1} MB/s", text.len() as f32 / 1e6 / secs);

            // какие токены используются чаще всего
            let mut freq = vec![0usize; tok.vocab_size()];
            for &id in &ids {
                freq[id as usize] += 1;
            }
            let unused = freq.iter().filter(|&&c| c == 0).count();
            println!("unused tokens:  {unused} of {}", tok.vocab_size());
            let mut top: Vec<(usize, u32)> = freq.iter().enumerate().map(|(id, &c)| (c, id as u32)).collect();
            top.sort_unstable_by(|a, b| b.cmp(a));
            let top: Vec<String> = top.iter().take(30).map(|&(_, id)| show(&tok, id)).collect();
            println!("most frequent:  {}", top.join(" "));
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// Токен в читаемом виде: пробел как «·», перевод строки как «↵», байты как <xx>.
fn show(tok: &Tokenizer, id: u32) -> String {
    let bytes = tok.token_bytes(id);
    let text = match std::str::from_utf8(bytes) {
        Ok(s) => s.replace(' ', "·").replace('\n', "↵"),
        Err(_) => bytes.iter().map(|b| format!("<{b:02x}>")).collect(),
    };
    format!("[{text}]")
}

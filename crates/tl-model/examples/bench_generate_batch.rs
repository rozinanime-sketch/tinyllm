//! Скорость генерации пачкой: промпты по `prompt` токенов, `new` новых токенов каждому.
//! Запуск: cargo run --release -p tl-model --example bench_generate_batch [small|medium] [batch] [prompt] [new] [gpu]

use std::time::Instant;

use tl_model::{Config, Model};
use tl_tensor::Rng;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match args.first().map(String::as_str) {
        Some("medium") => Config::medium(4096),
        _ => Config::small(4096),
    };
    let num = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (batch, prompt, new) = (num(1, 16), num(2, 350), num(3, 100));
    let mut rng = Rng::new(0);
    let model = Model::new(cfg.clone(), &mut rng);
    if args.iter().any(|a| a == "gpu") {
        println!("GPU: {}", model.to_gpu().expect("no GPU"));
    }
    let prompts: Vec<Vec<usize>> = (0..batch).map(|_| (0..prompt).map(|_| rng.gen_range(cfg.vocab_size)).collect()).collect();
    model.generate_batch(&prompts[..1], 2, None); // прогрев
    for n in [1, new] {
        let t0 = Instant::now();
        let out = model.generate_batch(&prompts, n, None);
        let secs = t0.elapsed().as_secs_f64();
        let tokens: usize = out.iter().map(Vec::len).sum();
        println!("batch {batch} × prompt {prompt}, {n} new: {secs:.2}s, {:.0} new tokens/s", tokens as f64 / secs);
    }
}

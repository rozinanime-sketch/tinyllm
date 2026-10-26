//! Скорость генерации: полный пересчёт контекста на каждый токен против KV-кэша.
//! Запуск: cargo run --release -p tl-model --example bench_generate

use std::time::Instant;

use tl_model::{Config, Model, Session};
use tl_tensor::Rng;

fn main() {
    let mut rng = Rng::new(0);
    let model = Model::new(Config::small(4096), &mut rng);
    let prompt: Vec<usize> = (0..128).map(|_| rng.gen_range(4096)).collect();
    let new_tokens = 100;
    // жадный выбор, чтобы оба способа шли по одним и тем же токенам
    let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();

    let t0 = Instant::now();
    let mut ids = prompt.clone();
    for _ in 0..new_tokens {
        let next = argmax(&model.next_token_logits(&ids));
        ids.push(next);
    }
    let full = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut session = Session::new(&model);
    let mut logits = session.feed(&prompt);
    let prefill = t0.elapsed().as_secs_f64();
    let mut cached_ids = prompt.clone();
    for _ in 0..new_tokens {
        let next = argmax(&logits);
        cached_ids.push(next);
        logits = session.feed(&[next]);
    }
    let cached = t0.elapsed().as_secs_f64();

    assert_eq!(ids, cached_ids, "both methods must generate the same tokens");
    println!("prompt 128 + {new_tokens} new tokens, small model");
    println!("full recompute: {full:.2}s ({:.1} tok/s)", new_tokens as f64 / full);
    println!("KV cache:       {cached:.2}s ({:.1} tok/s), of which prompt {prefill:.2}s", new_tokens as f64 / (cached - prefill));
}

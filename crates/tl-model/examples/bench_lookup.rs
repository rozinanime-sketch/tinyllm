//! Сравнение скорости стандартной генерации и Prompt Lookup спекулятивного декодирования.
//!
//! Запуск:
//!     cargo run --release -p tl-model --example bench_lookup

use std::time::Instant;
use tl_model::{greedy_no_repeat, Config, Model, Session};
use tl_tensor::Rng;

fn main() {
    let mut rng = Rng::new(42);
    let cfg = Config::small(4096);
    println!("Инициализация модели Config::small (~4.3M параметров)...");
    let model = Model::new(cfg, &mut rng);

    // Имитация RAG-промпта: контекст с фактами и цитатами, которые модель воспроизводит
    let mut prompt = Vec::new();
    // Заголовок и источник 1
    prompt.extend([100, 101, 102, 103, 104]);
    let fact = vec![500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510];
    prompt.extend_from_slice(&fact);
    // Другой текст
    prompt.extend([200, 201, 202, 203, 204]);
    // Вопрос, подводящий к факту
    prompt.extend([100, 101, 102]);

    let max_new = 48;

    // 1. Стандартная генерация (по одному токену)
    let t0 = Instant::now();
    let mut s1 = Session::new(&model);
    let mut logits = s1.feed(&prompt);
    let mut out_std = Vec::new();
    for _ in 0..max_new {
        let tok = greedy_no_repeat(&logits, &out_std);
        out_std.push(tok);
        logits = s1.feed(&[tok]);
    }
    let d1 = t0.elapsed();
    let tok_per_sec1 = max_new as f64 / d1.as_secs_f64();

    // 2. Спекулятивное декодирование с Prompt Lookup (Suffix Drafter)
    let t1 = Instant::now();
    let mut s2 = Session::new(&model);
    s2.feed(&prompt);
    let (out_lookup, steps) = s2.generate_with_lookup(max_new, None, 3, 4);
    let d2 = t1.elapsed();
    let tok_per_sec2 = max_new as f64 / d2.as_secs_f64();

    println!("--------------------------------------------------");
    println!("Результаты тестирования скорости генерации:");
    println!("  Стандартная генерация:  {:.1} tok/s ({:.2?}, {} вызовов модели)", tok_per_sec1, d1, max_new);
    println!("  Prompt Lookup декодер:  {:.1} tok/s ({:.2?}, {} вызовов модели)", tok_per_sec2, d2, steps);
    println!("  Ускорение (speedup):    {:.2}x", tok_per_sec2 / tok_per_sec1);
    println!("  Токены совпадают:       {}", if out_std == out_lookup { "ДА (100% эквивалентность)" } else { "НЕТ" });
    println!("--------------------------------------------------");
}

//! Сколько времени занимает один шаг обучения (forward + backward + AdamW).
//! Запуск: cargo run --release -p tl-model --example bench_step [debug|small|medium] [batch] [seq] [copy] [gpu] [clip|clip-old]
//! vary — длина каждого шага случайная от seq·0.8 до seq (как батчи SFT, дополненные до самого длинного)
//! clip — с отсечением нормы градиентов (одна синхронизация), clip-old — норма по одному параметру

use std::time::Instant;

use tl_model::{Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::Rng;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match args.first().map(String::as_str) {
        Some("debug") => Config::debug(4096),
        Some("medium") => Config::medium(4096),
        _ => Config::small(4096),
    };
    let batch: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let seq: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(cfg.max_seq_len);
    let cfg = Config { max_seq_len: cfg.max_seq_len.max(seq), copy_head: args.get(3).is_some_and(|a| a == "copy"), ..cfg };

    let mut rng = Rng::new(0);
    let model = Model::new(cfg.clone(), &mut rng);
    if args.iter().any(|a| a == "gpu") {
        println!("GPU: {}", model.to_gpu().expect("no GPU"));
    }
    let mut opt = AdamW::new(model.parameters(), AdamWConfig::default());
    let n = batch * seq;
    let ids: Vec<usize> = (0..n).map(|_| rng.gen_range(cfg.vocab_size)).collect();
    let targets: Vec<usize> = (0..n).map(|_| rng.gen_range(cfg.vocab_size)).collect();

    println!("{} params, batch {batch} × seq {seq} = {n} tokens/step", model.num_params());
    let clip = args.iter().find(|a| a.starts_with("clip")).cloned();
    let vary = args.iter().any(|a| a == "vary");
    let params = model.parameters();
    let steps: usize = std::env::var("TL_BENCH_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    // первый шаг — прогрев (видеокарта поднимает частоту, пул буферов заполняется)
    let loss = model.loss(&ids, &targets, batch);
    loss.backward();
    opt.step();
    opt.zero_grad();
    loss.item();
    let mut fwd = 0.0;
    let mut total = 0.0;
    let mut tokens = 0;
    for _ in 0..steps {
        let t = if vary { seq - rng.gen_range(seq / 5 + 1) } else { seq };
        let (ids, targets) = (&ids[..batch * t], &targets[..batch * t]);
        tokens += batch * t;
        let t0 = Instant::now();
        let loss = model.loss(ids, targets, batch);
        loss.item(); // на видеокарте операции ленивые: ждём, чтобы честно замерить прямой проход
        let t1 = Instant::now();
        opt.zero_grad();
        loss.backward();
        match clip.as_deref() {
            Some("clip-old") => {
                let sq: f64 = params.iter().map(tl_tensor::Tensor::grad_sq_sum).sum();
                std::hint::black_box(sq);
            }
            Some(_) => {
                tl_nn::clip_grad_norm(&params, f32::MAX); // только норма, без масштабирования — как в clip-old
            }
            None => {}
        }
        opt.step();
        tl_tensor::gpu::flush();
        fwd += (t1 - t0).as_secs_f64();
        total += t0.elapsed().as_secs_f64();
    }
    let (fwd, total) = (fwd / steps as f64, total / steps as f64);
    println!("forward {fwd:.2}s, full step {total:.2}s, {:.0} tokens/s", tokens as f64 / steps as f64 / total);
    if std::env::var("TL_PROFILE").is_ok() {
        print!("{}", tl_tensor::profile_report());
    }
}

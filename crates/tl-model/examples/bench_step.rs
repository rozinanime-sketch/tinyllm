//! Сколько времени занимает один шаг обучения (forward + backward + AdamW).
//! Запуск: cargo run --release -p tl-model --example bench_step [debug|small|medium|base] [batch] [seq] [copy] [gpu] [clip|clip-old]
//! vary — длина каждого шага случайная от seq·0.8 до seq (как батчи SFT, дополненные до самого длинного)
//! clip — с отсечением нормы градиентов (одна синхронизация), clip-old — норма по одному параметру

use std::time::Instant;

use tl_model::{Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::Rng;

fn on_gpu_early(args: &[String]) -> bool {
    args.iter().any(|a| a == "gpu")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match args.first().map(String::as_str) {
        Some("debug") => Config::debug(4096),
        Some("medium") => Config::medium(4096),
        Some("base") => Config::base(8192),
        _ => Config::small(4096),
    };
    let batch: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let seq: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(cfg.max_seq_len);
    let cfg = Config { max_seq_len: cfg.max_seq_len.max(seq), copy_head: args.get(3).is_some_and(|a| a == "copy"), ..cfg };

    let mut rng = Rng::new(0);
    let model = Model::new(cfg.clone(), &mut rng);
    if args.iter().any(|a| a == "gpu") {
        println!("GPU: {}", model.to_gpu().expect("no GPU"));
        if args.iter().any(|a| a == "fp16") {
            println!("fp16 matmul: {}", tl_tensor::gpu::set_fp16(true));
        }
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
    if on_gpu_early(&args) && std::env::var("TL_GRAPH_MEMORY").is_ok() {
        let all: u64 = tl_tensor::graph_memory(&loss).iter().map(|x| x.1).sum();
        println!("graph before backward: {} MB", all >> 20);
        for (op, bytes, n) in tl_tensor::graph_memory(&loss).into_iter().take(14) {
            println!("  {op:<16} {:>6} MB {:>5.1}%  {n} tensors", bytes >> 20, 100.0 * bytes as f64 / all as f64);
        }
    }
    loss.backward();
    opt.step();
    opt.zero_grad();
    loss.item();
    let mut fwd = 0.0;
    let mut total = 0.0;
    let mut tokens = 0;
    let on_gpu = args.iter().any(|a| a == "gpu");
    if on_gpu {
        tl_tensor::gpu::reset_stats();
    }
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
        if on_gpu && std::env::var("TL_GPU_DEBUG").is_ok() {
            eprintln!("step: {} GPU allocations so far", tl_tensor::gpu::stats().allocations);
        }
        fwd += (t1 - t0).as_secs_f64();
        total += t0.elapsed().as_secs_f64();
    }
    let (fwd, total) = (fwd / steps as f64, total / steps as f64);
    println!("forward {fwd:.2}s, full step {total:.2}s, {:.0} tokens/s", tokens as f64 / steps as f64 / total);
    if on_gpu {
        let (all, pooled, peak) = tl_tensor::gpu::memory();
        println!("GPU memory: {} MB allocated, {} MB of it idle in the pool, peak in use {} MB", all >> 20, pooled >> 20, peak >> 20);
        let st = tl_tensor::gpu::stats();
        let per = |x: f64| x / steps as f64;
        let wall = total;
        println!(
            "per step: GPU busy {:.0} ms ({:.0}% of the step), CPU waits {:.0} ms, CPU records/prepares {:.0} ms",
            1e3 * per(st.gpu_secs),
            100.0 * per(st.gpu_secs) / wall,
            1e3 * per(st.wait_secs),
            1e3 * (wall - per(st.wait_secs))
        );
        println!(
            "per step: {:.1} submits, {:.0} kernel launches, {:.1} downloads, {:.1} new GPU allocations",
            per(st.submits as f64),
            per(st.dispatches as f64),
            per(st.downloads as f64),
            per(st.allocations as f64)
        );
    }
    let kernels = tl_tensor::gpu::kernel_profile();
    if !kernels.is_empty() {
        let all: f64 = kernels.iter().map(|k| k.1).sum();
        println!("GPU time by kernel (per step):");
        for (name, secs, n) in kernels {
            let ms = 1e3 * secs / steps as f64;
            println!("  {name:<20} {ms:>7.1} ms {:>5.1}%  {:>5} launches", 100.0 * secs / all, n / steps as u64);
        }
    }
    if std::env::var("TL_PROFILE").is_ok() {
        print!("{}", tl_tensor::profile_report());
    }
}

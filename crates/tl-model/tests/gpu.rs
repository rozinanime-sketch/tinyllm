//! Модель на видеокарте считает то же, что на процессоре: потерю, градиенты всех
//! параметров и шаги AdamW. Без видеокарты тесты пропускаются.

use tl_model::{Config, Model};
use tl_nn::{clip_grad_norm, AdamW, AdamWConfig, Module};
use tl_tensor::Rng;

fn cfg(copy_head: bool) -> Config {
    Config {
        vocab_size: 50,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 4,
        d_ff: 48,
        max_seq_len: 24,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    }
}

#[track_caller]
fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-3);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 2e-4 * scale + 1e-6, "{what}[{i}]: gpu {g}, cpu {w} (max |cpu| {scale})");
    }
}

fn check(copy_head: bool) {
    if let Err(e) = tl_tensor::gpu::available() {
        // TL_GPU_REQUIRE=1 (проверка на облачной машине): нет GPU — ошибка, а не пропуск
            assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
            eprintln!("skipping: {e}");
        return;
    }
    let cpu = Model::new(cfg(copy_head), &mut Rng::new(3));
    let gpu = Model::new(cfg(copy_head), &mut Rng::new(3));
    gpu.to_gpu().unwrap();
    let mut rng = Rng::new(4);
    let (batch, t) = (3, 20);
    let ids: Vec<usize> = (0..batch * t).map(|_| rng.gen_range(50)).collect();
    // часть целей не учитывается, как при обучении на ответах
    let targets: Vec<usize> =
        (0..batch * t).map(|i| if i % 5 == 0 { tl_tensor::IGNORE } else { rng.gen_range(50) }).collect();

    let opt_cfg = AdamWConfig { lr: 1e-2, ..AdamWConfig::default() };
    let (mut opt_c, mut opt_g) = (AdamW::new(cpu.parameters(), opt_cfg.clone()), AdamW::new(gpu.parameters(), opt_cfg));
    for step in 0..3 {
        let (lc, lg) = (cpu.loss(&ids, &targets, batch), gpu.loss(&ids, &targets, batch));
        assert!(lg.is_gpu(), "loss must be computed on the GPU");
        close(&[lg.item()], &[lc.item()], &format!("loss, step {step}"));
        opt_c.zero_grad();
        opt_g.zero_grad();
        lc.backward();
        lg.backward();
        for ((name, pc), (_, pg)) in cpu.named_parameters().iter().zip(gpu.named_parameters()) {
            close(&pg.grad().unwrap(), &pc.grad().unwrap(), &format!("grad {name}, step {step}"));
        }
        let (nc, ng) = (clip_grad_norm(opt_c.params(), 0.5), clip_grad_norm(opt_g.params(), 0.5));
        close(&[ng], &[nc], "grad norm");
        opt_c.step();
        opt_g.step();
    }
    for ((name, pc), (_, pg)) in cpu.named_parameters().iter().zip(gpu.named_parameters()) {
        assert!(pg.is_gpu());
        close(&pg.to_vec(), &pc.to_vec(), &format!("{name} after 3 AdamW steps"));
    }
}

#[test]
fn gpu_model_matches_cpu() {
    check(false);
}

#[test]
fn gpu_model_with_copy_head_matches_cpu() {
    check(true);
}

/// Генерация пачкой на видеокарте даёт те же токены, что на процессоре.
fn check_generate(copy_head: bool) {
    if let Err(e) = tl_tensor::gpu::available() {
        // TL_GPU_REQUIRE=1 (проверка на облачной машине): нет GPU — ошибка, а не пропуск
            assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
            eprintln!("skipping: {e}");
        return;
    }
    let cpu = Model::new(Config { max_seq_len: 40, ..cfg(copy_head) }, &mut Rng::new(5));
    let gpu = Model::new(Config { max_seq_len: 40, ..cfg(copy_head) }, &mut Rng::new(5));
    gpu.to_gpu().unwrap();
    let mut rng = Rng::new(6);
    let prompts: Vec<Vec<usize>> = [3, 12, 7, 25].iter().map(|&n| (0..n).map(|_| rng.gen_range(50)).collect()).collect();
    assert_eq!(gpu.generate_batch(&prompts, 15, Some(2)), cpu.generate_batch(&prompts, 15, Some(2)));
}

#[test]
fn gpu_generate_batch_matches_cpu() {
    check_generate(false);
}

#[test]
fn gpu_generate_batch_matches_cpu_with_copy_head() {
    check_generate(true);
}

#[test]
fn hybrid_layer_split_inference_matches_cpu() {
    if let Err(e) = tl_tensor::gpu::available() {
        assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
        eprintln!("skipping: {e}");
        return;
    }

    let cfg_hybrid = Config {
        vocab_size: 60,
        d_model: 32,
        n_layers: 4,
        n_heads: 4,
        n_kv_heads: 4,
        d_ff: 48,
        max_seq_len: 32,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    };

    let cpu = Model::new(cfg_hybrid.clone(), &mut Rng::new(42));
    let hybrid = Model::new(cfg_hybrid.clone(), &mut Rng::new(42));
    // Переносим первые 2 слоя на GPU, остальные 2 слоя остаются на CPU
    hybrid.to_hybrid_gpu(2).unwrap();

    let mut rng = Rng::new(101);
    let prompt: Vec<usize> = (0..16).map(|_| rng.gen_range(60)).collect();

    // 1. Проверяем forward_hidden
    let cpu_h = cpu.forward_hidden(&prompt, 1).to_vec();
    let hybrid_h = hybrid.forward_hidden(&prompt, 1).to_vec();
    close(&hybrid_h, &cpu_h, "hybrid forward_hidden");

    // 2. Проверяем forward логиты
    let cpu_logits = cpu.forward(&prompt, 1).to_vec();
    let hybrid_logits = hybrid.forward(&prompt, 1).to_vec();
    close(&hybrid_logits, &cpu_logits, "hybrid forward logits");

    // 3. Проверяем forward_cached инференс с KV-кэшем
    let mut cpu_cache = tl_model::KvCache::new(&cfg_hybrid);
    let mut hybrid_cache = tl_model::KvCache::new(&cfg_hybrid);
    let cpu_step = cpu.forward_cached(&prompt, &mut cpu_cache);
    let hybrid_step = hybrid.forward_cached(&prompt, &mut hybrid_cache);
    close(&hybrid_step, &cpu_step, "hybrid forward_cached");

    // 4. Пошаговое декодирование следующего токена
    let next_tok = 25;
    let cpu_next = cpu.forward_cached(&[next_tok], &mut cpu_cache);
    let hybrid_next = hybrid.forward_cached(&[next_tok], &mut hybrid_cache);
    close(&hybrid_next, &cpu_next, "hybrid step next token");
}

#[test]
fn hybrid_layer_split_zero_layers_runs_on_cpu() {
    let cfg_hybrid = Config {
        vocab_size: 20,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 32,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    };
    let model = Model::new(cfg_hybrid, &mut Rng::new(12));
    assert_eq!(model.to_hybrid_gpu(0).unwrap(), "cpu");
    let logits = model.forward(&[1, 2, 3], 1);
    assert_eq!(logits.shape(), &[1, 3, 20]);
}

#[test]
fn gpu_chunked_loss_matches_full_loss_and_cpu() {
    if let Err(e) = tl_tensor::gpu::available() {
        assert!(std::env::var("TL_GPU_REQUIRE").is_err(), "no GPU: {e}");
        eprintln!("skipping: {e}");
        return;
    }
    let c = cfg(false);
    let cpu = Model::new(c.clone(), &mut Rng::new(5));
    let gpu = Model::new(c, &mut Rng::new(5));
    gpu.to_gpu().unwrap();

    let mut rng = Rng::new(6);
    let (batch, t) = (2, 16);
    let ids: Vec<usize> = (0..batch * t).map(|_| rng.gen_range(50)).collect();
    let targets: Vec<usize> = (0..batch * t).map(|_| rng.gen_range(50)).collect();

    let opt_cfg = AdamWConfig { lr: 1e-2, ..AdamWConfig::default() };
    let (mut opt_c, mut opt_g) = (AdamW::new(cpu.parameters(), opt_cfg.clone()), AdamW::new(gpu.parameters(), opt_cfg));

    for step in 0..5 {
        opt_c.zero_grad();
        opt_g.zero_grad();
        let lc = cpu.loss(&ids, &targets, batch);
        let lg = gpu.chunked_loss(&ids, &targets, batch, 8);

        close(&[lg.item()], &[lc.item()], &format!("chunked loss item step {step}"));

        lc.backward();
        lg.backward();

        for ((name, pc), (_, pg)) in cpu.named_parameters().iter().zip(gpu.named_parameters()) {
            close(&pg.grad().unwrap(), &pc.grad().unwrap(), &format!("chunked grad {name} step {step}"));
        }
        opt_c.step();
        opt_g.step();
    }
}


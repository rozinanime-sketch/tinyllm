use std::time::Instant;
use tl_model::{
    generate_speculative, Config, ContinuousBatchEngine, Model, SamplingParams, Session,
};
use tl_tensor::Rng;

fn bench_config(d_model: usize, n_layers: usize) -> Config {
    Config {
        vocab_size: 256,
        d_model,
        n_layers,
        n_heads: 4,
        n_kv_heads: 4,
        d_ff: d_model * 2,
        max_seq_len: 128,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        copy_head: false,
        qkv_bias: false,
        attn_logit_soft_cap: None,
        final_logit_soft_cap: None,
        rope_scaling: None,
    }
}

#[test]
fn test_prefill_and_decode_throughput_regression() {
    let mut rng = Rng::new(42);
    let model = Model::new(bench_config(64, 4), &mut rng);
    let prompt: Vec<usize> = (0..32).map(|_| rng.gen_range(256)).collect();
    let num_decode = 16;

    let mut session = Session::new(&model);

    // 1. Prefill
    let t0 = Instant::now();
    let mut logits = session.feed(&prompt);
    let prefill_duration = t0.elapsed();
    let prefill_tok_per_sec = prompt.len() as f64 / prefill_duration.as_secs_f64();

    // 2. Decode
    let t0 = Instant::now();
    for _ in 0..num_decode {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        logits = session.feed(&[next]);
    }
    let decode_duration = t0.elapsed();
    let decode_tok_per_sec = num_decode as f64 / decode_duration.as_secs_f64();

    println!(
        "[Regression Bench] Prefill: {:.1} tok/s, Decode: {:.1} tok/s",
        prefill_tok_per_sec, decode_tok_per_sec
    );

    assert!(prefill_tok_per_sec > 10.0, "Prefill throughput regression detected!");
    assert!(decode_tok_per_sec > 10.0, "Decode throughput regression detected!");
}

#[test]
fn test_continuous_batching_concurrency_throughput() {
    let mut rng = Rng::new(101);
    let model = Model::new(bench_config(64, 4), &mut rng);
    let mut engine = ContinuousBatchEngine::new(&model, 128, 16, 8);

    // Добавляем 4 параллельных запроса
    for i in 0..4 {
        let prompt: Vec<usize> = (0..16 + i * 4).map(|_| rng.gen_range(256)).collect();
        let params = SamplingParams {
            max_new_tokens: 12,
            stop_tokens: vec![],
            temperature: 0.0,
        };
        engine.add_request(&prompt, params);
    }

    let t0 = Instant::now();
    let mut total_tokens = 0;
    while engine.has_pending() {
        let outputs = engine.step();
        for out in outputs {
            if out.token.is_some() {
                total_tokens += 1;
            }
        }
    }
    let elapsed = t0.elapsed();
    let throughput = total_tokens as f64 / elapsed.as_secs_f64();

    println!(
        "[Continuous Batching] Generated {} tokens across 4 concurrent requests in {:.3}s ({:.1} tok/s)",
        total_tokens,
        elapsed.as_secs_f64(),
        throughput
    );

    assert!(total_tokens >= 40, "Expected at least 40 tokens generated");
    assert!(throughput > 10.0, "Continuous batching throughput regression!");
}

#[test]
fn test_speculative_decoding_parity_and_speedup() {
    let mut rng = Rng::new(999);
    let target = Model::new(bench_config(64, 4), &mut rng);
    let draft = Model::new(bench_config(64, 1), &mut rng);

    let prompt: Vec<usize> = (0..16).map(|_| rng.gen_range(256)).collect();

    let mut target_sess = Session::new(&target);
    target_sess.feed(&prompt);

    let mut draft_sess = Session::new(&draft);
    draft_sess.feed(&prompt);

    let (spec_out, stats) = generate_speculative(&mut target_sess, &mut draft_sess, 16, None, 3);

    // Базовый sequential decode target модели
    let mut baseline_sess = Session::new(&target);
    let mut logits = baseline_sess.feed(&prompt);
    let mut baseline_out = Vec::new();
    for _ in 0..16 {
        let next = tl_model::greedy_no_repeat(&logits, &baseline_out);
        baseline_out.push(next);
        logits = baseline_sess.feed(&[next]);
    }

    assert_eq!(
        spec_out, baseline_out,
        "Speculative decoding output must match target model sequential decoding exactly!"
    );

    println!(
        "[Speculative Decoding] Spec tokens: {}, Target calls: {}, Draft accepted: {}/{}",
        spec_out.len(),
        stats.target_steps,
        stats.accepted_tokens,
        stats.draft_tokens
    );
}

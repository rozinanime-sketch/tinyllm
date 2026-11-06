use tl_model::{greedy_no_repeat, Config, Model, Session};
use tl_tensor::Rng;

#[test]
fn speculative_decoding_exact_match_with_standard_target_generation() {
    let mut rng = Rng::new(42);

    // Target model: 4 layers
    let target_cfg = Config {
        vocab_size: 20,
        d_model: 32,
        n_layers: 4,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 128,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        final_logit_soft_cap: None,
        attn_logit_soft_cap: None,
        copy_head: false,
        qkv_bias: false,
        rope_scaling: None,
    };
    let target_model = Model::new(target_cfg.clone(), &mut rng);

    // Draft model: 1 layer (small and fast)
    let draft_cfg = Config {
        n_layers: 1,
        ..target_cfg.clone()
    };
    let draft_model = Model::new(draft_cfg, &mut rng);

    let prompt = vec![3, 7, 12, 1, 9, 15, 4, 8];

    // 1. Sequential ground-truth greedy generation directly from Target model
    let mut standard_session = Session::new(&target_model);
    let mut logits = standard_session.feed(&prompt);
    let mut standard_out = Vec::new();
    let num_tokens = 24;
    for _ in 0..num_tokens {
        let tok = greedy_no_repeat(&logits, &standard_out);
        standard_out.push(tok);
        logits = standard_session.feed(&[tok]);
    }

    // 2. Speculative decoding with Draft model (k = 3 draft tokens per step)
    let mut target_session = Session::new(&target_model);
    target_session.feed(&prompt);

    let mut draft_session = Session::new(&draft_model);
    draft_session.feed(&prompt);

    let (speculative_out, stats) = target_session.generate_speculative(&mut draft_session, num_tokens, None, 3);

    // Speculative decoding MUST be 100% bit-exact identical to sequential target generation!
    assert_eq!(
        standard_out, speculative_out,
        "Speculative decoding output MUST mathematically match target model output!"
    );
    assert_eq!(stats.total_tokens, num_tokens);

    println!(
        "Speculative decoding completed: {} tokens, {} target steps, {} drafts, {} accepted (rate: {:.1}%)",
        stats.total_tokens,
        stats.target_steps,
        stats.draft_tokens,
        stats.accepted_tokens,
        stats.acceptance_rate() * 100.0
    );
}

#[test]
fn speculative_decoding_stops_on_stop_token() {
    let mut rng = Rng::new(99);

    let target_cfg = Config {
        vocab_size: 15,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 64,
        rope_base: 10000.0,
        norm_eps: 1e-5,
        final_logit_soft_cap: None,
        attn_logit_soft_cap: None,
        copy_head: false,
        qkv_bias: false,
        rope_scaling: None,
    };
    let target_model = Model::new(target_cfg.clone(), &mut rng);
    let draft_model = Model::new(target_cfg, &mut rng);

    let prompt = vec![2, 5, 8];
    let mut target_session = Session::new(&target_model);
    let logits = target_session.feed(&prompt);
    let first_tok = greedy_no_repeat(&logits, &[]);

    // We set stop token to be the first predicted token
    let stop_token = first_tok;

    let mut draft_session = Session::new(&draft_model);
    draft_session.feed(&prompt);

    // Reset target session
    let mut target_session2 = Session::new(&target_model);
    target_session2.feed(&prompt);

    let (out, stats) = target_session2.generate_speculative(&mut draft_session, 20, Some(stop_token), 3);

    assert!(out.is_empty(), "Should stop immediately when next token is stop token");
    assert_eq!(stats.total_tokens, 0);
}

use tl_model::{Config, Model};
use tl_tensor::Rng;
use tl_tokenizer::{Tokenizer, DEFAULT_SPECIALS};
use tl_train::{prepare, train, Sampler, TokenData, TrainConfig, Windows};

fn tmp(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

#[test]
fn greedy_and_filters() {
    let logits = [1.0, 3.0, 2.0, -1.0];
    assert_eq!(Sampler::greedy().probabilities(&logits), vec![0.0, 1.0, 0.0, 0.0]);

    let top2 = Sampler { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0 }.probabilities(&logits);
    assert_eq!((top2[0], top2[3]), (0.0, 0.0));
    let e = 1f32.exp(); // p(3) / p(2) = e
    assert!((top2[1] - e / (e + 1.0)).abs() < 1e-6);

    // top_p маленький -> остаётся только самый вероятный токен
    let p = Sampler { temperature: 1.0, top_k: 0, top_p: 0.1, min_p: 0.0 }.probabilities(&logits);
    assert_eq!(p, vec![0.0, 1.0, 0.0, 0.0]);

    // min_p: отсекает всё, чья вероятность меньше p_max * min_p
    // В logits=[1.0, 3.0, 2.0, -1.0], max в индексе 1 (logit 3.0).
    // exp(3) ~ 20.08, exp(2) ~ 7.39, exp(1) ~ 2.72, exp(-1) ~ 0.37.
    // Если min_p = 0.5, то токен 2 имеет exp(2)/exp(3) = 1/e ~ 0.367 < 0.5, поэтому отсекается!
    let mp = Sampler { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.5 }.probabilities(&logits);
    assert_eq!(mp, vec![0.0, 1.0, 0.0, 0.0]);

    // без фильтров — обычный softmax, сумма 1
    let all = Sampler { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0 }.probabilities(&logits);
    assert!((all.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(all.iter().all(|&x| x > 0.0));
}

#[test]
fn sampling_follows_probabilities() {
    let logits = [0.0, (3.0f32).ln()]; // вероятности 1/4 и 3/4
    let s = Sampler { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0 };
    let mut rng = Rng::new(3);
    let ones = (0..4000).filter(|_| s.sample(&logits, &mut rng) == 1).count();
    assert!((2800..3200).contains(&ones), "token 1 chosen {ones} times of 4000");
}

#[test]
fn batches_are_shifted_windows() {
    let data = TokenData { vocab_size: 100, tokens: (0..50).collect() };
    let (ids, targets) = data.sample_batch(3, 5, &mut Rng::new(1));
    assert_eq!(ids.len(), 15);
    for (x, y) in ids.iter().zip(&targets) {
        assert_eq!(x + 1, *y);
    }
}

#[test]
fn prepare_splits_documents_and_roundtrips() {
    let tok = Tokenizer::train("hello world. hello doctor.", 256 + DEFAULT_SPECIALS.len() + 10, DEFAULT_SPECIALS, false);
    let corpus: String = (0..40).map(|i| format!("doc {i}<|endoftext|>")).collect();
    let (tr, va) = prepare(&corpus, &tok).unwrap();
    let eot = tok.special_id("<|endoftext|>").unwrap() as u16;
    assert_eq!(tr.tokens.iter().filter(|&&t| t == eot).count(), 38);
    assert_eq!(va.tokens.iter().filter(|&&t| t == eot).count(), 2);
    let ids: Vec<u32> = va.tokens.iter().map(|&t| t as u32).collect();
    assert_eq!(tok.decode(&ids), "doc 19<|endoftext|>doc 39<|endoftext|>");

    let path = tmp("val.bin");
    va.save(&path).unwrap();
    let back = TokenData::load(&path).unwrap();
    assert_eq!((back.vocab_size, back.tokens), (va.vocab_size, va.tokens));
}

#[test]
fn end_to_end_training_learns_the_pattern() {
    // повторяющийся текст: модель должна быстро понять закономерность
    let text = "Amiya: Doctor, wake up. Kal'tsit: Let them rest.\n".repeat(60);
    let tok = Tokenizer::train(&text, 256 + DEFAULT_SPECIALS.len() + 30, DEFAULT_SPECIALS, false);
    let corpus: String = (0..20).map(|_| format!("{text}<|endoftext|>")).collect();
    let (tr, va) = prepare(&corpus, &tok).unwrap();

    let cfg = Config { d_model: 32, n_layers: 1, n_heads: 2, d_ff: 64, max_seq_len: 24, ..Config::debug(tok.vocab_size()) };
    let model = Model::new(cfg, &mut Rng::new(0));
    let tcfg = TrainConfig {
        steps: 150,
        batch: 8,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup: 10,
        log_every: 50,
        eval_every: 150,
        eval_batches: 5,
        sample_tokens: 0,
        out_dir: tmp("run"),
        ..TrainConfig::default()
    };
    let (tr, va) = (Windows { data: &tr, seq_len: 24 }, Windows { data: &va, seq_len: 24 });
    let best = train(&model, &tok, &tr, &va, &tcfg, &mut |_| String::new()).unwrap();
    assert!(best < 0.5, "val loss {best} — pattern not learned");
    assert!(tmp("run/best.tlm").exists() && tmp("run/log.csv").exists());
}

fn sft_examples() -> Vec<tl_train::SftExample> {
    let ex = |q: &str, a: &str, gold| tl_train::SftExample {
        kind: "field:race".into(),
        lang: "en".into(),
        gold,
        prompt: format!("<|context|>\n[1] Amiya: Cautus\n[2] Texas: Vouivre\n<|user|>\n{q}\n<|assistant|>\n"),
        answer: a.into(),
    };
    vec![ex("Race of Texas?", "Vouivre [2].", 2), ex("Race of Amiya?", "Cautus [1].", 1)]
}

#[test]
fn sft_masks_everything_but_the_answer() {
    use tl_tensor::IGNORE;
    let text: String = sft_examples().iter().map(|e| format!("{}{}", e.prompt, e.answer)).collect();
    let tok = Tokenizer::train(&text, 256 + DEFAULT_SPECIALS.len() + 20, DEFAULT_SPECIALS, false);
    let examples = sft_examples();
    let data = tl_train::SftData::new(&examples, &tok, 512).unwrap();
    let eot = tok.special_id("<|endoftext|>").unwrap() as usize;

    let b = tl_train::Batches::sample(&data, 2, &mut Rng::new(0));
    let t = b.ids.len() / 2;
    for row in 0..2 {
        let targets = &b.targets[row * t..(row + 1) * t];
        let learned: Vec<u32> = targets.iter().filter(|&&x| x != IGNORE).map(|&x| x as u32).collect();
        // учатся ровно токены ответа и завершающий <|endoftext|>
        assert_eq!(*learned.last().unwrap() as usize, eot);
        let answer = tok.decode(&learned[..learned.len() - 1]);
        assert!(answer == "Vouivre [2]." || answer == "Cautus [1].", "{answer}");
        // всё, что учится, идёт одним куском в конце (до дополнения)
        let first = targets.iter().position(|&x| x != IGNORE).unwrap();
        let last = targets.iter().rposition(|&x| x != IGNORE).unwrap();
        assert!(targets[first..=last].iter().all(|&x| x != IGNORE));
    }

    // слишком длинные примеры пропускаются
    assert!(tl_train::SftData::new(&examples, &tok, 10).is_err());
}

#[test]
fn sft_end_to_end_memorizes_and_scores() {
    let examples = sft_examples();
    let text: String = examples.iter().map(|e| format!("{}{}", e.prompt, e.answer)).collect();
    let tok = Tokenizer::train(&text, 256 + DEFAULT_SPECIALS.len() + 30, DEFAULT_SPECIALS, false);
    let data = tl_train::SftData::new(&examples, &tok, 96).unwrap();

    let cfg = Config { d_model: 32, n_layers: 2, n_heads: 2, d_ff: 64, max_seq_len: 96, ..Config::debug(tok.vocab_size()) };
    let model = Model::new(cfg, &mut Rng::new(0));
    // вопросы различаются одним словом, так что нужно несколько сотен шагов
    let tcfg = TrainConfig {
        steps: 600,
        batch: 2,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup: 10,
        log_every: 300,
        eval_every: 600,
        eval_batches: 2,
        sample_tokens: 0,
        out_dir: tmp("sft"),
        ..TrainConfig::default()
    };
    train(&model, &tok, &data, &data, &tcfg, &mut |_| String::new()).unwrap();

    let m = tl_train::eval_qa(&model, &tok, &examples, 10, 2);
    assert_eq!((m.total, m.exact, m.cited_right), (2, 2, 2), "{}\n{:?}", m.report(), m.mistakes);
}

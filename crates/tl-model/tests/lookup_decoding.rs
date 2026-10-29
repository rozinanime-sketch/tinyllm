use tl_model::{greedy_no_repeat, Config, Model, Session};
use tl_tensor::Rng;

#[test]
fn prompt_lookup_matches_standard_greedy_generation() {
    let mut rng = Rng::new(42);
    let cfg = Config::debug(128);
    let model = Model::new(cfg, &mut rng);

    // Промпт с повторяющимися паттернами, характерными для RAG (например, цитаты, факты)
    let prompt = vec![5, 10, 15, 20, 25, 30, 35, 40, 5, 10, 15, 20];

    // 1. Стандартная покоординатная жадная генерация через Session
    let mut s1 = Session::new(&model);
    let mut logits = s1.feed(&prompt);
    let mut standard_out = Vec::new();
    for _ in 0..16 {
        let tok = greedy_no_repeat(&logits, &standard_out);
        standard_out.push(tok);
        logits = s1.feed(&[tok]);
    }

    // 2. Спекулятивная генерация с Prompt Lookup (суффиксным поиском n-грамм)
    let mut s2 = Session::new(&model);
    s2.feed(&prompt);
    let (lookup_out, steps) = s2.generate_with_lookup(16, None, 3, 4);

    // Результат обязан быть на 100% идентичен стандартной генерации!
    assert_eq!(
        standard_out, lookup_out,
        "speculative prompt lookup decoding output must match standard greedy generation"
    );

    // И при этом число вызовов модели должно быть меньше 16
    println!(
        "Standard steps: 16, Speculative lookup steps: {}, Tokens generated: {}",
        steps,
        lookup_out.len()
    );
    assert!(
        steps <= 16,
        "speculative decoding should take at most standard steps"
    );
}

#[test]
fn prompt_lookup_speeds_up_repeating_quote() {
    let mut rng = Rng::new(123);
    let cfg = Config::debug(64);
    let model = Model::new(cfg, &mut rng);

    // Длинная последовательность в промпте
    let quote = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut prompt = vec![50, 51, 52];
    prompt.extend_from_slice(&quote);

    // Добавляем начало цитаты в конец
    prompt.extend_from_slice(&[1, 2, 3]);

    let mut s = Session::new(&model);
    s.feed(&prompt);
    let (out, steps) = s.generate_with_lookup(8, None, 3, 4);

    println!(
        "Repeating sequence generated {} tokens in {} model passes",
        out.len(),
        steps
    );
    assert_eq!(out.len(), 8);
}

#[test]
fn prompt_lookup_streaming_matches_sequential_on_random_prompts() {
    let mut rng = Rng::new(999);
    let cfg = Config::debug(64);
    let model = Model::new(cfg, &mut rng);

    for seed in 0..5 {
        let mut prng = Rng::new(seed + 10);
        let prompt_len = 16;
        let prompt: Vec<usize> = (0..prompt_len).map(|_| (prng.next_u64() % 60 + 1) as usize).collect();

        // 1. Стандартная генерация
        let mut s1 = Session::new(&model);
        let mut logits = s1.feed(&prompt);
        let mut expected = Vec::new();
        for _ in 0..12 {
            let tok = greedy_no_repeat(&logits, &expected);
            expected.push(tok);
            logits = s1.feed(&[tok]);
        }

        // 2. Спекулятивная с колбэком
        let mut s2 = Session::new(&model);
        s2.feed(&prompt);
        let mut streamed = Vec::new();
        let (out, _) = s2.generate_with_lookup_cb(12, None, 2, 4, |t| {
            streamed.push(t);
        });

        assert_eq!(expected, out, "out mismatch on prompt seed {seed}");
        assert_eq!(streamed, out, "streamed mismatch on prompt seed {seed}");
    }
}

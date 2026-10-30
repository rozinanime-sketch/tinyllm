use tl_model::JsonGrammar;

#[test]
fn validates_json_primitives() {
    let cases = [
        "\"hello world\"",
        "12345",
        "-42",
        "true",
        "false",
        "null",
    ];

    for s in cases {
        let mut grammar = JsonGrammar::new();
        assert!(grammar.feed_bytes(s.as_bytes()), "failed on {s}");
        assert!(grammar.is_done() || grammar.can_accept(b' '), "{s} should be valid or complete on whitespace");
    }
}

#[test]
fn validates_nested_json_object_and_arrays() {
    let json_text = r#"{"name": "Amiya", "level": 90, "skills": ["Chimera", "Spirit Burst"], "active": true, "extra": null}"#;
    let mut grammar = JsonGrammar::new();

    for &b in json_text.as_bytes() {
        assert!(grammar.feed_byte(b), "rejected byte '{}' ({b})", b as char);
    }
    assert!(grammar.is_done(), "grammar should be done after valid JSON object");
}

#[test]
fn rejects_invalid_json_syntax() {
    let bad_cases = [
        "{name: 123}",           // ключ без кавычек
        r#"{"key": "val","#,     // висячая запятая
        r#"{"key": "val", }"#,   // висячая запятая перед закрытием
        r#"{"arr": [1, 2, }}"#,  // несовпадающая скобка
        r#"{"unclosed": "string"#,
        "tru",                   // неполное слово
        "xyz",                   // мусор
    ];

    for bad in bad_cases {
        let mut grammar = JsonGrammar::new();
        let valid = grammar.feed_bytes(bad.as_bytes()) && grammar.is_done();
        assert!(!valid, "grammar falsely accepted bad JSON: {bad}");
    }
}

#[test]
fn mask_logits_enforces_syntactically_valid_generation() {
    let vocab: Vec<Vec<u8>> = vec![
        b"{" .to_vec(),
        b"}" .to_vec(),
        b"[" .to_vec(),
        b"]" .to_vec(),
        b":" .to_vec(),
        b"," .to_vec(),
        b"\"" .to_vec(),
        b"name" .to_vec(),
        b"Amiya" .to_vec(),
        b" " .to_vec(),
        b"true" .to_vec(),
        b"123" .to_vec(),
        b"bad_token" .to_vec(),
    ];

    let mut grammar = JsonGrammar::new();
    let mut generated_bytes = Vec::new();

    // Задаём фиксированный желаемый сценарий через смещение логитов
    let target_tokens = ["{", "\"", "name", "\"", ":", " ", "\"", "Amiya", "\"", "}"];

    for expected in target_tokens {
        let mut logits = vec![0.0f32; vocab.len()];
        // Даём наивысший приоритет нужному токену
        for (i, v) in vocab.iter().enumerate() {
            if v == expected.as_bytes() {
                logits[i] = 100.0;
            }
        }

        grammar.mask_logits(&vocab, &mut logits);

        // Жадный выбор среди немаскированных токенов
        let best_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap();

        assert!(
            logits[best_tok] > f32::NEG_INFINITY,
            "no valid token available according to grammar!"
        );
        let chosen_bytes = &vocab[best_tok];
        assert_eq!(chosen_bytes, expected.as_bytes());

        assert!(grammar.feed_bytes(chosen_bytes));
        generated_bytes.extend_from_slice(chosen_bytes);
    }

    assert!(grammar.is_done());
    let generated_str = String::from_utf8(generated_bytes).unwrap();
    assert_eq!(generated_str, "{\"name\": \"Amiya\"}");
}

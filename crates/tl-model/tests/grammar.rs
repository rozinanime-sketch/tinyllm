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

#[test]
fn rejects_invalid_json_numbers_rfc8259() {
    let invalid_numbers = [
        "01",
        "00",
        "-01",
        "1.",
        "1e+",
        "1e-",
        "1e",
        "--1",
        "-.",
        ".5",
        "+5",
        "1.2.3",
        "1e2e3",
        "1.e2",
        "-",
    ];

    for bad in invalid_numbers {
        // Проверяем как standalone
        let mut grammar = JsonGrammar::new();
        let fully_valid = grammar.feed_bytes(bad.as_bytes()) && grammar.is_done();
        assert!(!fully_valid, "grammar falsely accepted invalid standalone number: {bad}");

        // Проверяем в контексте массива [bad]
        let mut grammar_arr = JsonGrammar::new();
        let arr_input = format!("[{bad}]");
        let arr_valid = grammar_arr.feed_bytes(arr_input.as_bytes()) && grammar_arr.is_done();
        assert!(!arr_valid, "grammar falsely accepted invalid number in array: [{bad}]");
    }
}

#[test]
fn validates_valid_json_numbers_rfc8259() {
    let valid_numbers = [
        "0",
        "-0",
        "123",
        "-456",
        "0.5",
        "-0.01",
        "1e5",
        "1.2e+3",
        "-3.4E-5",
        "0e0",
        "1000",
    ];

    for val in valid_numbers {
        let mut grammar = JsonGrammar::new();
        assert!(grammar.feed_bytes(val.as_bytes()), "failed to feed valid number: {val}");
        assert!(grammar.is_done(), "valid number should be complete: {val}");

        let mut grammar_arr = JsonGrammar::new();
        let arr_input = format!("[{val}]");
        assert!(grammar_arr.feed_bytes(arr_input.as_bytes()), "failed in array: [{val}]");
        assert!(grammar_arr.is_done(), "array with number should be done: [{val}]");
    }
}

#[test]
fn rejects_unescaped_control_chars_and_invalid_unicode() {
    let bad_strings = [
        "\"hello\x00world\"",
        "\"hello\x01world\"",
        "\"hello\tworld\"",
        "\"hello\nworld\"",
        "\"hello\rworld\"",
        "\"\\u\"",
        "\"\\u1\"",
        "\"\\u12\"",
        "\"\\u123\"",
        "\"\\u123g\"",
        "\"\\uZZZZ\"",
    ];

    for bad in bad_strings {
        let mut grammar = JsonGrammar::new();
        let valid = grammar.feed_bytes(bad.as_bytes()) && grammar.is_done();
        assert!(!valid, "grammar falsely accepted bad string / unicode: {bad}");
    }
}

#[test]
fn accepts_valid_escapes_and_unicode_sequences() {
    let valid_cases = [
        r#""\"""#,
        r#""\\""#,
        r#""\/""#,
        r#""\b""#,
        r#""\f""#,
        r#""\n""#,
        r#""\r""#,
        r#""\t""#,
        r#""\u0020""#,
        r#""\u12ab""#,
        r#""\uABCD""#,
        r#"{"key\u0020name": "val\n\t\u1234"}"#,
    ];

    for val in valid_cases {
        let mut grammar = JsonGrammar::new();
        assert!(grammar.feed_bytes(val.as_bytes()), "failed on valid string/escape: {val}");
        assert!(grammar.is_done(), "should be complete: {val}");
    }
}

#[test]
fn validates_valid_utf8_strings_and_keys() {
    let valid_multibyte = [
        "\"Привет, мир!\"",
        "\"阿米娅 (Amiya)\"",
        "\"アーミヤ\"",
        "\"Родос Айленд 🌟 🐱 🚀\"",
        r#"{"оператор": "Амия", "город": "Лунмэнь", "ранг": "⭐⭐⭐⭐⭐⭐"}"#,
    ];

    for s in valid_multibyte {
        let mut grammar = JsonGrammar::new();
        assert!(grammar.feed_bytes(s.as_bytes()), "failed to accept valid UTF-8: {s}");
        assert!(grammar.is_done(), "grammar should be done for valid UTF-8: {s}");
    }
}

#[test]
fn rejects_invalid_or_truncated_utf8_sequences() {
    // 1. Недопустимые байты в строке (0xFF, 0xC0 overlong, изолированный continuation 0x80)
    let bad_byte_cases: Vec<Vec<u8>> = vec![
        vec![b'"', 0xFF, b'"'],
        vec![b'"', 0xC0, 0x80, b'"'],
        vec![b'"', 0xC1, 0x80, b'"'],
        vec![b'"', 0x80, b'"'],
        vec![b'"', 0xF5, 0x80, 0x80, 0x80, b'"'],
    ];

    for bad in bad_byte_cases {
        let mut grammar = JsonGrammar::new();
        let valid = grammar.feed_bytes(&bad) && grammar.is_done();
        assert!(!valid, "grammar falsely accepted invalid UTF-8 bytes: {bad:?}");
    }

    // 2. Оборванный UTF-8 символ перед закрывающей кавычкой
    // 'П' в UTF-8 — это [0xD0, 0x9F]. Передаём только 0xD0 и сразу кавычку.
    let truncated_before_quote = vec![b'"', 0xD0, b'"'];
    let mut grammar = JsonGrammar::new();
    assert!(!grammar.feed_bytes(&truncated_before_quote));

    // 3. Оборванный 3-байтовый символ (китайский '阿': [0xE9, 0x98, 0xBF])
    let truncated_3byte = vec![b'"', 0xE9, 0x98, b'"'];
    let mut grammar = JsonGrammar::new();
    assert!(!grammar.feed_bytes(&truncated_3byte));

    // 4. Оборванный UTF-8 на конце ввода без кавычки
    let truncated_eof = vec![b'"', 0xD0];
    let mut grammar = JsonGrammar::new();
    assert!(grammar.feed_bytes(&truncated_eof));
    assert!(!grammar.is_done(), "truncated UTF-8 at EOF must not be done");
}

use tl_tokenizer::{Tokenizer, DEFAULT_SPECIALS};

const SAMPLE: &str = "\
Kal'tsit: Doctor, you need to rest.
Amiya: Doctor, Rhodes Island is waiting for you.
Doctor: I see. Rhodes Island... Kal'tsit, Amiya, let's go.
Amiya: Yes, Doctor!";

fn trained() -> Tokenizer {
    Tokenizer::train(SAMPLE, 256 + DEFAULT_SPECIALS.len() + 40, DEFAULT_SPECIALS, false)
}

#[test]
fn roundtrip_any_text() {
    let tok = trained();
    for text in [
        SAMPLE,
        "Совсем другой текст на русском, которого не было в обучении.",
        "罗德岛 🙂 tabs\tand\n\nnewlines  double  spaces ",
        "",
    ] {
        assert_eq!(tok.decode(&tok.encode(text)), text);
    }
}

#[test]
fn frequent_words_become_single_tokens() {
    let tok = trained();
    let ids = tok.encode(" Doctor");
    assert_eq!(ids.len(), 1, "' Doctor' -> {ids:?}");
    // незнакомое слово разбивается на байты/куски, но всё равно кодируется
    assert!(tok.encode(" Originium").len() > 1);
}

#[test]
fn untrained_tokenizer_is_plain_bytes() {
    let tok = Tokenizer::from_merges(vec![], &[]);
    assert_eq!(tok.encode("hé"), vec![104, 0xC3, 0xA9]);
    assert_eq!(tok.vocab_size(), 256);
}

#[test]
fn special_tokens() {
    let tok = trained();
    let eot = tok.special_id("<|endoftext|>").unwrap();
    let user = tok.special_id("<|user|>").unwrap();
    assert!(tok.is_special(eot) && tok.is_special(user));
    assert_eq!(tok.vocab_size(), eot as usize + DEFAULT_SPECIALS.len());

    let ids = tok.encode("<|user|>Hi<|endoftext|><|endoftext|>");
    assert_eq!(ids[0], user);
    assert_eq!(&ids[ids.len() - 2..], &[eot, eot]);
    assert_eq!(tok.decode(&ids), "<|user|>Hi<|endoftext|><|endoftext|>");
    // обычный текст никогда не даёт спецтокен
    assert!(!tok.encode("<|endoftext").iter().any(|&id| tok.is_special(id)));
}

#[test]
fn save_and_load_give_identical_tokenizer() {
    let tok = trained();
    let loaded = Tokenizer::from_text(&tok.to_text()).unwrap();
    assert_eq!(loaded.vocab_size(), tok.vocab_size());
    assert_eq!(loaded.encode(SAMPLE), tok.encode(SAMPLE));
    assert!(Tokenizer::from_text("garbage").is_err());
}

#[test]
fn training_is_deterministic() {
    assert_eq!(trained().to_text(), trained().to_text());
}

#[test]
fn encoding_matches_training_segmentation() {
    // каждое слияние должно реально использоваться: токен 256 + r
    // при кодировании собственного байтового представления даёт ровно себя
    let tok = trained();
    for id in 256..(256 + tok.num_merges() as u32) {
        let text = String::from_utf8_lossy(tok.token_bytes(id)).into_owned();
        if text.as_bytes() == tok.token_bytes(id) && tl_tokenizer::pretokenize(&text).len() == 1 {
            assert_eq!(tok.encode(&text), vec![id], "token {id} {text:?}");
        }
    }
}

//! Предразбиение текста на «слова», внутри которых потом работает BPE.
//!
//! Правила как у GPT-2, но без регулярных выражений:
//! - непрерывные буквы, цифры или прочие символы образуют один кусок;
//! - один пробел перед куском приклеивается к нему: " Doctor", " ...";
//! - остальные пробелы и переводы строк идут отдельными кусками.

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Space,
    Letter,
    Digit,
    Other,
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else {
        Class::Other
    }
}

pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    // конец серии символов того же класса, начиная с позиции i
    let run_end = |i: usize| {
        let c = class(chars[i].1);
        let mut j = i + 1;
        while j < n && class(chars[j].1) == c {
            j += 1;
        }
        j
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = if class(chars[i].1) != Class::Space {
            run_end(i)
        } else {
            let ws_end = run_end(i);
            let followed_by_word = ws_end < n;
            if followed_by_word && chars[ws_end - 1].1 == ' ' {
                if ws_end - 1 > i {
                    // оставляем последний пробел следующему слову
                    ws_end - 1
                } else {
                    // одиночный пробел: забираем его вместе со словом
                    run_end(ws_end)
                }
            } else {
                ws_end
            }
        };
        out.push(&text[byte_at(i)..byte_at(end)]);
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_spaces_and_punctuation() {
        assert_eq!(
            pretokenize("Kal'tsit: Doctor,  wake up...\n\nAmiya 142cm"),
            vec![
                "Kal", "'", "tsit", ":", " Doctor", ",", " ", " wake", " up", "...", "\n\n", "Amiya",
                " 142", "cm"
            ]
        );
    }

    #[test]
    fn unicode_and_edges() {
        assert_eq!(pretokenize("Привет, мир!"), vec!["Привет", ",", " мир", "!"]);
        assert_eq!(pretokenize("  end  "), vec![" ", " end", "  "]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
        // склейка кусков всегда даёт исходный текст
        let s = "Rhodes Island — 罗德岛 🙂 x\t\ty";
        assert_eq!(pretokenize(s).concat(), s);
    }
}

//! Переводчик вопросов RU/ZH -> EN. Корпус, поиск и модель — по-английски: русский своей модели
//! почти не нужен, если вопрос перевести до поиска. Переводчик — та же модель (tl-model),
//! дообученная на парах «русский вопрос -> английский» (`scripts/make_translate.py`:
//! вопросы генератора и Tatoeba). Имена заменяются до него (`Names::normalize`).

use tl_model::Model;
use tl_tokenizer::Tokenizer;

use crate::Result;

/// Где лежит переводчик по умолчанию.
pub const DEFAULT_PATH: &str = "data/models/translate.tlm";

/// Его словарь: свой, не словарь отвечающей модели (у той может быть другой, например v3-8k).
/// Меняется через `TL_TRANSLATOR_TOKENIZER`.
pub const DEFAULT_TOKENIZER: &str = "data/models/arknights-ru-4k.bpe";

/// Самый длинный перевод в токенах: вопросы короткие.
const MAX_TOKENS: usize = 80;

pub struct Translator {
    pub model: Model,
    pub tok: Tokenizer,
}

impl Translator {
    pub fn load(model_path: &str, tokenizer_path: &str) -> Result<Translator> {
        let model = Model::load(model_path)?;
        let tok = Tokenizer::load(tokenizer_path)?;
        if model.cfg.vocab_size != tok.vocab_size() {
            return Err(format!("translator {model_path}: vocab {} but tokenizer has {}", model.cfg.vocab_size, tok.vocab_size()).into());
        }
        Ok(Translator { model, tok })
    }

    /// Словарь переводчика: `TL_TRANSLATOR_TOKENIZER`, иначе [`DEFAULT_TOKENIZER`].
    pub fn tokenizer_path() -> String {
        std::env::var("TL_TRANSLATOR_TOKENIZER").unwrap_or_else(|_| DEFAULT_TOKENIZER.to_string())
    }

    /// Переводчик по умолчанию: из `TL_TRANSLATOR` (`off` — без него), иначе [`DEFAULT_PATH`],
    /// если файл есть; словарь — [`Translator::tokenizer_path`]. Ошибка загрузки печатается, и
    /// система работает без перевода.
    pub fn load_default() -> Option<Translator> {
        let path = std::env::var("TL_TRANSLATOR").unwrap_or_else(|_| DEFAULT_PATH.to_string());
        if path == "off" || (path == DEFAULT_PATH && !std::path::Path::new(&path).exists()) {
            return None;
        }
        Translator::load(&path, &Self::tokenizer_path()).map_err(|e| eprintln!("translator: {e}")).ok()
    }

    /// Переводит один вопрос.
    pub fn translate(&self, question: &str) -> String {
        self.translate_many(&[question]).remove(0)
    }

    /// Промпт как в обучающих парах; `ru:` / `zh:` — язык вопроса.
    pub fn prompt(question: &str, lang: &str) -> String {
        format!("<|user|>\n{lang}: {question}\n<|assistant|>\n")
    }

    /// Переводит русские и китайские вопросы (остальные — как есть). На видеокарте — пачкой. Английские
    /// куски (имена, названия, цитаты) переводчику не видны: они за метками (см. [`protect`]).
    pub fn translate_many(&self, questions: &[&str]) -> Vec<String> {
        let todo: Vec<(usize, &str)> = (0..questions.len()).filter_map(|i| lang_of(questions[i]).map(|l| (i, l))).collect();
        let protected: Vec<(String, Vec<String>)> = todo.iter().map(|&(i, _)| protect(questions[i])).collect();
        let prompts: Vec<String> = protected.iter().zip(&todo).map(|((q, _), &(_, l))| Self::prompt(q, l)).collect();
        let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
        let mut out: Vec<String> = questions.iter().map(|q| q.to_string()).collect();
        let answers = tl_train::sft::answer_batch(&self.model, &self.tok, &refs, MAX_TOKENS);
        for ((((i, _), (_, spans)), t), ref_prompt) in todo.into_iter().zip(&protected).zip(answers).zip(&refs) {
            if std::env::var("TL_DEBUG_TRANSLATE").is_ok() {
                eprintln!("[DEBUG_TR] input={:?} prompt={:?} -> raw_answer={:?}", questions[i], ref_prompt, t);
            }
            // пустой перевод или потерянная метка — хуже исходного вопроса
            if let Some(mut t) = restore(&t, spans).filter(|t| !t.trim().is_empty()) {
                let q_lower = questions[i].to_lowercase();
                let mut t_lower = t.to_lowercase();
                let bad_drift = (q_lower.contains("рост") || q_lower.contains("высок") || q_lower.contains("раса")
                    || q_lower.contains("родин") || q_lower.contains("родил") || q_lower.contains("опыт"))
                    && (t_lower.contains("enemy") || t_lower.contains("module"));
                if bad_drift {
                    continue;
                }

                // Детерминированное восстановление намерения (Hybrid Rule Guard):
                // Малый SFT-переводчик иногда упрощает «Какой пол у #1?» -> «What is #1?», теряя поле вопроса.
                if let Some(name) = spans.first() {
                    let has_gender = q_lower.split(|c: char| !c.is_alphabetic()).any(|w| w == "пол" || w == "пола" || w == "полу" || w == "полом");
                    if has_gender && !t_lower.contains("gender") {
                        t = format!("What gender is {name}?");
                        t_lower = t.to_lowercase();
                    } else if (q_lower.contains("раса") || q_lower.contains("расы") || q_lower.contains("расе")) && !t_lower.contains("race") {
                        t = format!("What is the race of {name}?");
                        t_lower = t.to_lowercase();
                    } else if (q_lower.contains("рост") || q_lower.contains("ростом") || q_lower.contains("роста")) && !t_lower.contains("tall") && !t_lower.contains("height") {
                        t = format!("How tall is {name}?");
                        t_lower = t.to_lowercase();
                    } else if (q_lower.contains("родом") || q_lower.contains("родился") || q_lower.contains("родилась")) && !t_lower.contains("born") && !t_lower.contains("from") && !t_lower.contains("where") {
                        t = format!("Where was {name} born?");
                        t_lower = t.to_lowercase();
                    } else if (q_lower.contains("день рождения") || q_lower.contains("когда родил")) && !t_lower.contains("birthday") && !t_lower.contains("birth") {
                        t = format!("When is {name}'s birthday?");
                        t_lower = t.to_lowercase();
                    }
                }

                out[i] = t;
            }
        }
        out
    }
}

/// Язык вопроса для переводчика: `ru` (кириллица), `zh` (иероглифы) или None — переводить не надо.
pub fn lang_of(q: &str) -> Option<&'static str> {
    if crate::is_cyrillic_text(q) {
        Some("ru")
    } else if q.chars().any(|c| crate::names::is_cjk(c) && c.is_alphanumeric()) {
        Some("zh")
    } else {
        None
    }
}

/// Английские куски вопроса — за метками `#1`, `#2`…: (вопрос с метками, куски по порядку).
/// Кусок — подряд идущие слова латиницей или цифрами («Executor the Ex Foedere», «3-1 Meeting
/// (After Operation)») или цитата в кавычках без кириллицы. Маленький переводчик портит их при
/// копировании («Muzzle's Elegy» -> «Exuzzle's Elegy»), а переводить их не нужно.
pub fn protect(q: &str) -> (String, Vec<String>) {
    let mut spans: Vec<String> = Vec::new();
    let mut out = String::new();
    let put = |out: &mut String, span: &str, spans: &mut Vec<String>| {
        let k = match spans.iter().position(|s| s == span) {
            Some(k) => k,
            None => {
                spans.push(span.to_string());
                spans.len() - 1
            }
        };
        out.push_str(&format!("#{}", k + 1));
    };
    let latin = |w: &str| {
        w.chars().any(|c| c.is_ascii_alphanumeric()) && !crate::is_cyrillic_text(w) && !w.chars().any(crate::names::is_cjk)
    };
    let mut rest = q;
    while !rest.is_empty() {
        // цитата целиком, если в ней нет кириллицы
        if let Some((open, close)) = [('«', '»'), ('"', '"'), ('“', '”')].into_iter().find(|(o, _)| rest.starts_with(*o)) {
            let inner = &rest[open.len_utf8()..];
            if let Some(end) = inner.find(close) {
                let quote = &inner[..end];
                if latin(quote) {
                    out.push(open);
                    put(&mut out, quote, &mut spans);
                    out.push(close);
                    rest = &inner[end + close.len_utf8()..];
                    continue;
                }
            }
        }
        // серия латинских слов (между ними — только пробелы)
        let words: Vec<&str> = rest.split(' ').collect();
        let n = words.iter().take_while(|w| latin(w)).count();
        if n > 0 {
            let mut span = words[..n].join(" ");
            // знаки в конце — не часть названия: «Amiya?» -> «Amiya» + «?»
            let keep = span.trim_end_matches(['?', '!', '.', ',', ':', ';', '»', '"', '“', '”']).len();
            let tail = span.split_off(keep);
            put(&mut out, &span, &mut spans);
            out.push_str(&tail);
            rest = &rest[words[..n].join(" ").len()..];
            continue;
        }
        // не латиница: до следующего пробела или кавычки
        let c = rest.chars().next().unwrap();
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    (out, spans)
}

/// Метки перевода — обратно в куски.
/// Если модель сгенерировала `#` без цифры (например, `#'s birthday` или `Where is # from?`),
/// подставляем соответствующий кусок по порядку.
pub fn restore(t: &str, spans: &[String]) -> Option<String> {
    if spans.is_empty() {
        return Some(t.to_string());
    }
    let mut out = String::new();
    let mut seen = vec![false; spans.len()];
    let mut rest = t;
    while let Some(at) = rest.find('#') {
        out.push_str(&rest[..at]);
        let digits: String = rest[at + 1..].chars().take_while(|c| c.is_ascii_digit()).collect();
        let k: usize = match digits.parse::<usize>() {
            Ok(k) => k,
            Err(_) if spans.len() == 1 => 1,
            Err(_) => seen.iter().position(|&s| !s).map(|p| p + 1).unwrap_or(1),
        };
        let span = spans.get(k.checked_sub(1)?)?;
        seen[k - 1] = true;
        out.push_str(span);
        rest = &rest[at + 1 + digits.len()..];
    }
    out.push_str(rest);
    // Если все метки подставлены, или если единственная метка уже содержится в переводе
    if seen.iter().all(|&s| s) {
        Some(out)
    } else if spans.len() == 1 && t.contains(&spans[0]) {
        Some(t.to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_pieces_hide_behind_marks() {
        let (q, spans) = protect("Как действует навык «Muzzle's Elegy» у Executor the Ex Foedere?");
        assert_eq!(q, "Как действует навык «#1» у #2?");
        assert_eq!(spans, ["Muzzle's Elegy", "Executor the Ex Foedere"]);
        assert_eq!(
            restore("What does #2's skill #1 do?", &spans).unwrap(),
            "What does Executor the Ex Foedere's skill Muzzle's Elegy do?"
        );
        // потерянная метка — перевода нет
        assert_eq!(restore("What does the skill #1 do?", &spans), None);
        let (q, spans) = protect("О чём сцена 3-1 Meeting (After Operation)?");
        assert_eq!((q.as_str(), spans[0].as_str()), ("О чём сцена #1?", "3-1 Meeting (After Operation)"));
        let (q, spans) = protect("Yato 是什么种族？");
        assert_eq!((q.as_str(), spans[0].as_str()), ("#1 是什么种族？", "Yato"));
        assert_eq!((lang_of("Yato 是什么种族？"), lang_of("Кто такая Amiya?"), lang_of("Who is Amiya?")), (Some("zh"), Some("ru"), None));
        let (q, spans) = protect("Почему Вавилон распался?");
        assert_eq!((q.as_str(), spans.len()), ("Почему Вавилон распался?", 0));
    }
}

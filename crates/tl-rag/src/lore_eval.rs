//! Проверка всего пути «вопрос → ответ» на вопросах, заданных как их задал бы человек:
//! нормализация имён → поиск → промпт → ответ модели. В отличие от `tl-train eval-qa`,
//! источники здесь находит поиск, поэтому видно, кто ошибается: поиск или модель.
//!
//! Формат вопросов (jsonl):
//! `{"id", "kind", "q", "doc": [части названия нужного документа], "any": [ключевые слова ответа]}`
//! или `{"id", "kind", "q", "no_answer": true}` — ответа в текстах игры нет.
//! Необязательные поля: `"seen": false` — сущность не попадала в обучающую часть SFT
//! (проверка чтения источника, а не памяти), `"lang": "ru" | "en"`.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::index::{Hit, Index};
use crate::qa::{NO_ANSWER_EN, NO_ANSWER_RU};
use crate::{expand_query, Answerer, Result};

pub struct Question {
    pub id: String,
    pub kind: String,
    pub q: String,
    pub docs: Vec<String>,
    pub any: Vec<String>,
    pub no_answer: bool,
    pub seen: bool,
    pub lang: String,
}

pub fn load(path: &str) -> Result<Vec<Question>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let strings = |v: &Value| -> Vec<String> {
        v.as_array().into_iter().flatten().filter_map(|s| s.as_str().map(String::from)).collect()
    };
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
        let q = Question {
            id: v["id"].as_str().unwrap_or("").to_string(),
            kind: v["kind"].as_str().unwrap_or("other").to_string(),
            q: v["q"].as_str().ok_or_else(|| format!("{path}:{}: no \"q\"", i + 1))?.to_string(),
            docs: strings(&v["doc"]),
            any: strings(&v["any"]),
            no_answer: v["no_answer"].as_bool().unwrap_or(false),
            seen: v["seen"].as_bool().unwrap_or(true),
            lang: v["lang"].as_str().unwrap_or("").to_string(),
        };
        if !q.no_answer && (q.docs.is_empty() || q.any.is_empty()) {
            return Err(format!("{path}:{}: needs \"doc\" and \"any\", or \"no_answer\": true", i + 1).into());
        }
        out.push(q);
    }
    Ok(out)
}

/// Результат по одному вопросу.
pub struct Outcome {
    pub normalized: String,
    /// Запрос поиска (у русского вопроса с переводчиком — по переводу).
    pub query: String,
    /// Место нужного документа в выдаче поиска (с 1), если он там есть.
    pub rank: Option<usize>,
    /// Номер нужного источника в промпте (с 1), если он туда попал.
    pub in_prompt: Option<usize>,
    pub answer: String,
    pub correct: bool,
    /// Ссылка [n] в ответе указывает на источник, где (в том виде, как его видит модель)
    /// действительно есть ответ. Нужный документ может быть не один: у Texas и
    /// Texas the Omertosa одна родина.
    pub cited: bool,
}

fn is_no_answer(answer: &str) -> bool {
    let a = answer.to_lowercase();
    a.contains(&NO_ANSWER_EN.to_lowercase()) || a.contains(&NO_ANSWER_RU.to_lowercase())
}

/// `part` входит в название целым словом справа: «Operator file: W» не совпадает с «Operator file: Warfarin».
fn title_has(title: &str, part: &str) -> bool {
    title.match_indices(part).any(|(i, _)| !title[i + part.len()..].starts_with(|c: char| c.is_alphanumeric()))
}

fn position(hits: &[Hit], docs: &[String]) -> Option<usize> {
    hits.iter().position(|h| docs.iter().any(|d| title_has(&h.title, d))).map(|i| i + 1)
}

/// Задаёт вопрос так же, как `tl-rag ask` со своей моделью, и проверяет ответ.
pub fn run_one(
    q: &Question,
    index: &mut Index,
    collection: &str,
    names: &crate::names::Names,
    answerer: &dyn Answerer,
    translator: Option<&crate::translate::Translator>,
    k: i64,
) -> Result<Outcome> {
    Ok(run_all(std::slice::from_ref(q), index, collection, names, answerer, translator, k)?.remove(0))
}

/// Все вопросы: сначала поиск и промпты, потом ответы разом (`complete_many`: своя модель
/// на видеокарте отвечает пачками), потом проверка. С переводчиком русские вопросы ищутся
/// по английскому переводу (модель видит исходный вопрос: язык ответа — по нему).
pub fn run_all(
    questions: &[Question],
    index: &mut Index,
    collection: &str,
    names: &crate::names::Names,
    answerer: &dyn Answerer,
    translator: Option<&crate::translate::Translator>,
    k: i64,
) -> Result<Vec<Outcome>> {
    struct Asked {
        normalized: String,
        query: String,
        rank: Option<usize>,
        in_prompt: Option<usize>,
        prompt: String,
        /// Спрашивать модель (иначе — отказ системы: поиск пуст или ответа нет по классификатору).
        ask: bool,
    }
    let mut asked = Vec::with_capacity(questions.len());
    let normalized: Vec<String> = questions.iter().map(|q| names.normalize(&q.q)).collect();
    let for_search: Vec<String> = match translator {
        Some(t) => t.translate_many(&normalized.iter().map(String::as_str).collect::<Vec<_>>()),
        None => normalized.clone(),
    };
    for ((q, normalized), searched) in questions.iter().zip(normalized).zip(for_search) {
        let query = expand_query(&searched);
        // переведённый вопрос — модели по-английски с пометкой языка ответа (как в парах
        // make-qa --ru-as-en): «[ru] What is Amiya's race?»
        let normalized = match crate::translate::lang_of(&normalized) {
            Some(lang) if translator.is_some() && searched != normalized => crate::qa::lang_mark(lang, &searched),
            _ => normalized,
        };
        let hits = index.search(collection, &query, k)?;
        let (prompt, used) = answerer.prompt(&normalized, &query, &hits);
        let ask = !hits.is_empty() && !answerer.refuses(&query, &used);
        asked.push(Asked { rank: position(&hits, &q.docs), in_prompt: position(&used, &q.docs), normalized, query, prompt, ask });
    }
    // ничего не нашлось или ответа нет — модель не спрашиваем, система отказывается сама
    // (так же отвечает tl-web)
    let prompts: Vec<String> = asked.iter().filter(|a| a.ask).map(|a| a.prompt.clone()).collect();
    let mut answers = answerer.complete_many(&prompts)?.into_iter();
    let mut out = Vec::with_capacity(questions.len());
    for (q, a) in questions.iter().zip(asked) {
        let refusal = if crate::is_cyrillic_text(&q.q) { crate::qa::NO_ANSWER_RU } else { crate::qa::NO_ANSWER_EN };
        let answer = if a.ask { answers.next().unwrap_or_default() } else { refusal.to_string() };
        // строка-цитата («Цитата [n]: «…»») — не ответ: верность и ссылка — по самому ответу
        let answer_only = crate::qa::final_answer(&answer).to_string();
        let lower = answer_only.to_lowercase();
        let correct = if q.no_answer {
            is_no_answer(&answer_only)
        } else {
            !is_no_answer(&answer_only) && q.any.iter().any(|w| lower.contains(&w.to_lowercase()))
        };
        let shown = crate::leaks::sources(&a.prompt);
        let has_answer = |n: usize| {
            shown.get(n.wrapping_sub(1)).is_some_and(|src| {
                let src = src.to_lowercase();
                q.any.iter().any(|w| src.contains(&w.to_lowercase()))
            })
        };
        let cited = !q.no_answer && tl_train::sft::citations(&answer_only).into_iter().any(has_answer);
        out.push(Outcome { normalized: a.normalized, query: a.query, rank: a.rank, in_prompt: a.in_prompt, answer, correct, cited });
    }
    Ok(out)
}

/// Итоги по видам вопросов и по срезам (`by:seen`, `by:unseen`, `by:ru`, `by:en`).
/// Поиск, промпт и ссылки считаются только по вопросам, у которых есть нужный документ
/// (`with_doc`); верность ответа — по всем.
#[derive(Default, Clone, Copy)]
pub struct Tally {
    pub total: usize,
    pub with_doc: usize,
    pub found: usize,
    pub in_prompt: usize,
    pub correct: usize,
    pub cited: usize,
}

pub fn tally(results: &[(&Question, Outcome)]) -> BTreeMap<String, Tally> {
    let mut by_kind: BTreeMap<String, Tally> = BTreeMap::new();
    for (q, o) in results {
        let split = if q.seen { "by:seen" } else { "by:unseen" };
        let mut keys = vec![q.kind.clone(), "ALL".to_string(), split.to_string()];
        if !q.lang.is_empty() {
            keys.push(format!("by:{}", q.lang));
        }
        for key in keys {
            let t = by_kind.entry(key).or_default();
            t.total += 1;
            t.with_doc += !q.no_answer as usize;
            t.found += o.rank.is_some() as usize;
            t.in_prompt += o.in_prompt.is_some() as usize;
            t.correct += o.correct as usize;
            t.cited += o.cited as usize;
        }
    }
    by_kind
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_no_answer_in_both_languages() {
        assert!(is_no_answer(NO_ANSWER_RU));
        assert!(is_no_answer(&format!("{NO_ANSWER_EN} [1]")));
        assert!(!is_no_answer("The race of Amiya is Cautus [1]."));
    }

    #[test]
    fn finds_the_expected_document() {
        let hit = |t: &str| Hit { chunk_id: 0, title: t.into(), canon: true, text: String::new(), score: 1.0 };
        let hits = [hit("Operator file: Texas"), hit("Operator file: Amiya")];
        assert_eq!(position(&hits, &["Operator file: Amiya".into()]), Some(2));
        assert_eq!(position(&hits, &["Skadi".into(), "Texas".into()]), Some(1));
        assert_eq!(position(&hits, &["W".into()]), None);
        assert_eq!(position(&[hit("Operator file: Warfarin")], &["Operator file: W".into()]), None);
        assert_eq!(position(&[hit("Operator file: W")], &["Operator file: W".into()]), Some(1));
        assert_eq!(position(&[hit("Evil Time Part 1 — 0-1 Collapse")], &["0-1 Collapse".into()]), Some(1));
    }
}

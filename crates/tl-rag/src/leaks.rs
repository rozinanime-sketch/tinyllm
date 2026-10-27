//! Детектор подсказок в обучающих парах: признаки промпта, по которым ответ угадывается
//! без чтения вопроса или источников.
//!
//! Модель охотно «срезает угол»: если тип вопроса однозначно виден по виду источников
//! (сцены рядом только с вопросами о репликах), она перестаёт читать вопрос. Так `medium`
//! отвечал «Hoshiguma says this» на «How tall is Hoshiguma?». Здесь для каждого признака,
//! который ответ выдавать не должен, считается, насколько хорошо он его угадывает:
//! для каждого значения признака берём самый частый ответ (угадывание по большинству)
//! и сравниваем с угадыванием вообще без признака.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use crate::Result;

/// Один пример: признаки (имя → значение) и цели (имя → значение).
pub struct Row {
    pub features: Vec<(&'static str, String)>,
    pub targets: Vec<(&'static str, String)>,
}

/// Источники промпта: «[n] …» до следующего источника или вопроса.
pub fn sources(prompt: &str) -> Vec<&str> {
    let body = prompt.split("<|user|>").next().unwrap_or(prompt);
    let mut out = Vec::new();
    let mut rest = body;
    let mut n = 1;
    while let Some(start) = rest.find(&format!("[{n}] ")) {
        let after = &rest[start..];
        let end = after.find(&format!("\n[{}] ", n + 1)).map_or(after.len(), |e| e + 1);
        out.push(&after[..end]);
        rest = &after[end..];
        n += 1;
    }
    out
}

fn source_type(src: &str) -> &'static str {
    let title = src.split_once("] ").map_or(src, |(_, t)| t);
    if title.starts_with("Operator file") {
        "dossier"
    } else {
        "scene"
    }
}

pub fn row(v: &Value) -> Option<Row> {
    let prompt = v["prompt"].as_str()?;
    let srcs = sources(prompt);
    let types: Vec<&str> = srcs.iter().map(|s| source_type(s)).collect();
    let kind = v["kind"].as_str()?.split(':').next()?.to_string();
    let question = prompt.split("<|user|>\n").nth(1).unwrap_or("");
    let features = vec![
        ("source types", types.join(",")),
        ("any scene", types.contains(&"scene").to_string()),
        ("last source type", types.last().unwrap_or(&"none").to_string()),
        ("number of sources", srcs.len().to_string()),
        ("prompt length / 400", (prompt.chars().count() / 400).to_string()),
        // для сравнения: признак, который и должен определять тип, — первое слово вопроса
        ("question's first word (expected)", question.split_whitespace().next().unwrap_or("").to_lowercase()),
    ];
    let targets = vec![("question kind", kind), ("needed source", v["gold"].to_string())];
    Some(Row { features, targets })
}

/// Доля примеров, угаданных «по большинству» при знании признака, и без него.
pub struct Leak {
    pub feature: &'static str,
    pub target: &'static str,
    pub accuracy: f32,
    pub baseline: f32,
}

pub fn measure(rows: &[Row]) -> Vec<Leak> {
    let Some(first) = rows.first() else { return Vec::new() };
    let mut out = Vec::new();
    for (ti, (target, _)) in first.targets.iter().enumerate() {
        let mut overall: HashMap<&str, usize> = HashMap::new();
        for r in rows {
            *overall.entry(&r.targets[ti].1).or_default() += 1;
        }
        let baseline = *overall.values().max().unwrap_or(&0) as f32 / rows.len() as f32;
        for (fi, (feature, _)) in first.features.iter().enumerate() {
            let mut by_value: HashMap<&str, HashMap<&str, usize>> = HashMap::new();
            for r in rows {
                *by_value.entry(&r.features[fi].1).or_default().entry(&r.targets[ti].1).or_default() += 1;
            }
            let hits: usize = by_value.values().map(|c| *c.values().max().unwrap_or(&0)).sum();
            out.push(Leak { feature, target, accuracy: hits as f32 / rows.len() as f32, baseline });
        }
    }
    out
}

pub fn load(path: &str) -> Result<Vec<Row>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
        rows.extend(row(&v));
    }
    Ok(rows)
}

/// Таблица «вид источников → типы вопросов», чтобы видеть саму подсказку, а не только её силу.
pub fn crosstab(rows: &[Row], feature: &str, target: &str) -> BTreeMap<String, BTreeMap<String, usize>> {
    let mut t: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for r in rows {
        let f = r.features.iter().find(|(n, _)| *n == feature).map(|(_, v)| v.clone()).unwrap_or_default();
        let g = r.targets.iter().find(|(n, _)| *n == target).map(|(_, v)| v.clone()).unwrap_or_default();
        *t.entry(f).or_default().entry(g).or_default() += 1;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex(kind: &str, gold: usize, sources: &[&str]) -> Value {
        let srcs: Vec<String> = sources.iter().map(|s| s.to_string()).collect();
        serde_json::json!({"kind": kind, "gold": gold, "prompt": crate::qa::format_prompt(&srcs, "What race is Amiya?")})
    }

    #[test]
    fn finds_the_scene_leak() {
        // вопросы о досье — только с досье, о репликах — только со сценами: вид источников выдаёт тип
        let mut rows = Vec::new();
        for _ in 0..10 {
            rows.extend(row(&ex("field:race", 1, &["Operator file: A\n[Race] X", "Operator file: B"])));
            rows.extend(row(&ex("who_said", 2, &["Scene 1\nA: hi", "Scene 2\nB: yo"])));
        }
        let leaks = measure(&rows);
        let scene = leaks.iter().find(|l| l.feature == "any scene" && l.target == "question kind").unwrap();
        assert_eq!((scene.accuracy, scene.baseline), (1.0, 0.5));
        assert_eq!(crosstab(&rows, "any scene", "question kind")["true"]["who_said"], 10);
    }

    #[test]
    fn splits_sources() {
        let p = crate::qa::format_prompt(&["Operator file: A\n[Race] X".into(), "Scene\nA: [2] hi".into()], "q");
        let s = sources(&p);
        assert_eq!(s.len(), 2);
        assert_eq!((source_type(s[0]), source_type(s[1])), ("dossier", "scene"));
    }
}

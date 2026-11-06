//! Переранжирование найденного: BM25 даёт кандидатов, градиентный бустинг (tl-boost,
//! LambdaRank) переставляет их по признакам пары «вопрос — фрагмент».
//!
//! BM25 видит только слова. Он не знает, что на «How tall is Hoshiguma?» нужен кусок досье
//! с [Height], а не кусок с [Clinical Analysis], и что для цитаты важны слова подряд,
//! а не по отдельности. Модель учится на вопросах из генератора обучающих пар: там известно,
//! в каком фрагменте лежит ответ.

use crate::index::{find_names, Hit};

/// Имена признаков в порядке [`features`].
pub const FEATURES: &[&str] = &[
    "bm25",
    "bm25 / best",
    "bm25 rank",
    "is dossier",
    "dossier of the asked name",
    "title mentions the name",
    "name mentions in text",
    // длина, а не «есть ли»: в кавычках бывает и реплика (8+ слов), и название навыка (2–3)
    "words in the quote",
    "asked field",
    "has the asked field",
    "asks about a scene",
    "scene title in question",
    "question words in text",
    "question 3-grams in text",
    "words in chunk",
    "starts with the scene summary",
];

/// Что спрашивают: поле досье и слова вопроса (после `expand_query`), которые на него указывают.
/// Порядок важен: «birth» есть и в дате, и в месте рождения, поэтому дата проверяется первой
/// по «when/date», а место — по «where/from/born».
pub const FIELDS: &[(&[&str], &str)] = &[
    (&["height", "tall", "рост", "ростом", "роста"], "[Height]"),
    (&["race", "раса", "расы", "расой", "расе"], "[Race]"),
    (&["birthday", "date", "when", "дата", "когда"], "[Date of Birth]"),
    (&["place", "where", "from", "born", "откуда", "родом", "родина"], "[Place of Birth]"),
    (&["gender", "male", "female", "пол"], "[Gender]"),
    (&["combat", "experience", "fighting", "опыт", "боевой"], "[Combat Experience]"),
];
pub const CLASS_WORDS: &[&str] = &["class", "класс", "класса", "классу"];

pub const ARKNIGHTS_CLASSES: &[&str] = &[
    "guard", "caster", "sniper", "defender", "medic", "supporter", "specialist", "vanguard",
    "гвардеец", "заклинатель", "кастер", "снайпер", "защитник", "медик", "поддержка", "саппорт", "специалист", "авангард",
];

/// Проверяет, содержит ли найденный источник информацию о классе персонажа/оператора.
pub fn hit_has_class(hit: &Hit) -> bool {
    let lower_title = hit.title.to_lowercase();
    let lower_text = hit.text.to_lowercase();
    let first_line = lower_text.lines().next().unwrap_or("");

    // 1. Формат Operator file: X (Class, faction)
    if (lower_title.contains("operator file:") || first_line.contains("operator file:"))
        && (lower_title.contains(" (") || first_line.contains(" ("))
    {
        let bracket_content = lower_title
            .split_once(" (")
            .or_else(|| first_line.split_once(" ("))
            .map(|(_, r)| r);
        if let Some(content) = bracket_content {
            if ARKNIGHTS_CLASSES.iter().any(|&c| content.contains(c)) {
                return true;
            }
        }
    }

    // 2. Явное поле [Class] или «Класс:»
    if lower_text.contains("[class]") || lower_text.contains("класс:") || lower_text.contains("class:") {
        return true;
    }

    // 3. Упоминание одного из 8 классов рядом со словом оператор/персонаж
    ARKNIGHTS_CLASSES.iter().any(|&c| {
        (lower_title.contains(c) || first_line.contains(c))
            && (lower_text.contains("operator") || lower_text.contains("оператор") || lower_text.contains("class") || lower_text.contains("класс"))
    })
}

pub fn words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// Текст в кавычках «…», "…" или “…”, если есть.
pub fn quoted(q: &str) -> Option<&str> {
    for (open, close) in [('«', '»'), ('"', '"'), ('“', '”')] {
        if let Some(a) = q.find(open) {
            let rest = &q[a + open.len_utf8()..];
            if let Some(b) = rest.find(close) {
                return Some(&rest[..b]);
            }
        }
    }
    None
}

/// Вопрос о сцене: «what happens», «происходит», «перескажи»...
pub fn asks_about_scene(query: &str) -> bool {
    words(query).iter().any(|w| crate::qa::SCENE_WORDS.contains(&w.as_str()))
}

/// Номер спрашиваемого поля: 1..=6 — поля досье, 7 — класс, 0 — не поле.
pub fn asked_field(q_words: &[String]) -> usize {
    let has = |list: &[&str]| q_words.iter().any(|w| list.contains(&w.as_str()));
    if let Some(i) = FIELDS.iter().position(|(ws, _)| has(ws)) {
        return i + 1;
    }
    if has(CLASS_WORDS) {
        7
    } else {
        0
    }
}

/// Признаки кандидата `hit` (место `rank` в выдаче BM25, лучшая оценка `best`) для запроса
/// `query`; `names` — имена операторов, найденные в запросе.
pub fn features(query: &str, names: &[String], hit: &Hit, rank: usize, best: f32) -> Vec<f32> {
    let q_words = words(query);
    let text = hit.text.to_lowercase();
    let t_words = words(&hit.text);
    let field = asked_field(&q_words);
    let has_field = match field {
        0 => 0.0,
        7 => hit_has_class(hit) as u8 as f32,
        f => hit.text.contains(FIELDS[f - 1].1) as u8 as f32,
    };
    let content: Vec<&String> = q_words.iter().filter(|w| w.chars().count() > 2).collect();
    let overlap = if content.is_empty() {
        0.0
    } else {
        content.iter().filter(|w| t_words.contains(w)).count() as f32 / content.len() as f32
    };
    // для цитаты — тройки слов только из неё, иначе мешают «Who says … says»
    let tri_src = quoted(query).map_or_else(|| q_words.clone(), words);
    let tri: Vec<String> = tri_src.windows(3).map(|w| w.join(" ")).collect();
    let t_joined = format!(" {} ", t_words.join(" "));
    let tri_overlap = if tri.is_empty() {
        0.0
    } else {
        tri.iter().filter(|t| t_joined.contains(&format!(" {t} "))).count() as f32 / tri.len() as f32
    };
    let short_title = hit.title.split_once(" — ").map_or(hit.title.as_str(), |(_, r)| r);
    let quote = quoted(query).map_or(0, |q| q.split_whitespace().count());
    vec![
        hit.score,
        if best > 0.0 { hit.score / best } else { 0.0 },
        rank as f32,
        crate::qa::is_dossier(&hit.title) as u8 as f32,
        names.iter().any(|n| hit.title == format!("Operator file: {n}") || hit.title == format!("Character: {n}")) as u8 as f32,
        names.iter().any(|n| hit.title.contains(n.as_str())) as u8 as f32,
        names.iter().map(|n| text.matches(&n.to_lowercase()).count()).sum::<usize>() as f32,
        quote as f32,
        field as f32,
        has_field,
        asks_about_scene(query) as u8 as f32,
        (short_title.len() > 3 && query.contains(short_title)) as u8 as f32,
        overlap,
        tri_overlap,
        t_words.len() as f32,
        starts_with_summary(&hit.text) as u8 as f32,
    ]
}

/// Первый кусок сцены: за названием идёт краткое содержание — строка не «Имя: реплика»
/// (так его кладёт tl-data). Только в нём ответ на «что происходит в …».
fn starts_with_summary(text: &str) -> bool {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let (Some(title), Some(second)) = (lines.next(), lines.next()) else { return false };
    let dialogue = second.split_once(": ").is_some_and(|(who, _)| who.split_whitespace().count() <= 3);
    !crate::qa::is_dossier(title) && !dialogue && second.split_whitespace().count() >= 8
}

/// Где лежит обученный ранжировщик по умолчанию.
pub const DEFAULT_PATH: &str = "data/models/rerank.tlb";

/// Путь к ранжировщику по умолчанию: из `TL_RERANK` (`off` — без него), иначе [`DEFAULT_PATH`],
/// если файл есть.
pub fn default_path() -> Option<String> {
    let path = std::env::var("TL_RERANK").unwrap_or_else(|_| DEFAULT_PATH.to_string());
    let off = path == "off" || (path == DEFAULT_PATH && !std::path::Path::new(&path).exists());
    (!off).then_some(path)
}

/// Ранжировщик по умолчанию ([`default_path`]). Ошибка загрузки печатается, и поиск остаётся
/// чистым BM25.
pub fn load_default() -> Option<Reranker> {
    Reranker::load(&default_path()?).map_err(|e| eprintln!("reranker: {e}")).ok()
}

pub struct Reranker {
    pub model: tl_boost::Model,
}

impl Reranker {
    pub fn load(path: &str) -> crate::Result<Reranker> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let model = tl_boost::Model::load(&text)?;
        if model.feature_names.iter().map(String::as_str).ne(FEATURES.iter().copied()) {
            return Err(format!("{path}: reranker was trained on other features, retrain it (tl-rag train-rerank)").into());
        }
        Ok(Reranker { model })
    }

    /// Переставляет кандидатов по оценке модели (порядок BM25 — при равенстве).
    pub fn rerank(&self, query: &str, operator_names: &[String], hits: Vec<Hit>) -> Vec<Hit> {
        let names = find_names(query, operator_names);
        let best = hits.iter().map(|h| h.score).fold(0.0, f32::max);
        let mut scored: Vec<(f32, usize, Hit)> = hits
            .into_iter()
            .enumerate()
            .map(|(r, h)| (self.model.predict(&features(query, &names, &h, r, best)), r, h))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.into_iter().map(|(_, _, h)| h).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(title: &str, body: &str, score: f32) -> Hit {
        Hit { chunk_id: 0, title: title.into(), canon: true, text: format!("{title}\n{body}"), score }
    }

    #[test]
    fn features_see_the_asked_field_and_quotes() {
        let names = vec!["Hoshiguma".to_string()];
        let q = "How tall is Hoshiguma? height";
        let basic = hit("Operator file: Hoshiguma", "[Race] Oni\n[Height] 184cm", 10.0);
        let clinic = hit("Operator file: Hoshiguma", "[Clinical Analysis] normal", 12.0);
        let f = |h: &Hit, r| features(q, &names, h, r, 12.0);
        let (a, b) = (f(&basic, 1), f(&clinic, 0));
        let at = |name: &str| FEATURES.iter().position(|f| *f == name).unwrap();
        assert_eq!((a[at("asked field")], a[at("has the asked field")], b[at("has the asked field")]), (1.0, 1.0, 0.0));
        assert_eq!(a[at("dossier of the asked name")], 1.0);
        let field_of = |q: &str| asked_field(&words(q));
        assert_eq!(field_of("Where was Texas born? birth"), 4);
        assert_eq!(field_of("When is Texas's birthday? birth date"), 3);
        assert_eq!(field_of("К какому классу относится Texas? class"), 7);
        assert_eq!(a.len(), FEATURES.len());

        let scene = hit("Story — 1-1 Start", "Amiya: We must leave the city before night falls.", 5.0);
        let qq = "Who says \"We must leave the city before night falls\"? says";
        let s = features(qq, &[], &scene, 0, 5.0);
        assert_eq!((s[at("words in the quote")], s[at("question 3-grams in text")]), (8.0, 1.0));
        let skill = features("Как действует навык «Healing Up» у Ansel?", &[], &scene, 0, 5.0);
        assert_eq!(skill[at("words in the quote")], 2.0);
        let s = features("What happens in 1-1 Start? happens", &[], &scene, 0, 5.0);
        assert_eq!((s[at("asks about a scene")], s[at("scene title in question")]), (1.0, 1.0));
        assert_eq!(s[at("starts with the scene summary")], 0.0);
        let first = hit("Story — 1-1 Start", "Amiya and the Doctor escape Chernobog as the city falls apart.\nAmiya: Go!", 5.0);
        assert_eq!(features("q", &[], &first, 0, 5.0)[at("starts with the scene summary")], 1.0);
    }
}

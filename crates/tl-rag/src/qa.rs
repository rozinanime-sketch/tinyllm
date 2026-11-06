//! Обучающие пары «источники + вопрос → ответ со ссылкой» для дообучения своей модели.
//!
//! Пары строятся из уже собранных документов по шаблонам: поля досье оперативников,
//! краткие содержания сцен, реплики персонажей. Нужный источник стоит среди отвлекающих
//! того же вида (у всех досье есть поле [Race]), так что модель учится находить
//! источник про нужного персонажа, а не копировать первое попавшееся значение.
//! Часть примеров вообще без нужного источника — модель учится говорить «не знаю».

use std::collections::HashSet;

use tl_tensor::Rng;

use crate::chunk::{chunk_document, ChunkConfig};

/// Документ из базы.
pub struct Doc {
    pub title: String,
    /// "story" или "operator_file" (metadata.kind из tl-data).
    pub kind: String,
    pub body: String,
}

#[derive(Clone, Debug)]
pub struct QaExample {
    /// "field:race", "summary", "who_said", ...
    pub kind: String,
    pub lang: &'static str,
    /// Персонаж или сцена, о которых вопрос: по ним делится train/eval.
    pub entity: String,
    pub sources: Vec<String>,
    pub question: String,
    pub answer: String,
    /// Номер нужного источника (с 1) или 0, если ответа в источниках нет.
    pub gold: usize,
}

impl QaExample {
    pub fn prompt(&self) -> String {
        format_prompt(&self.sources, &self.question)
    }
}

/// Формат запроса к своей модели. Один и тот же при обучении и при ответе на вопросы.
pub fn format_prompt(sources: &[String], question: &str) -> String {
    let mut s = String::from("<|context|>\n");
    for (i, src) in sources.iter().enumerate() {
        s += &format!("[{}] {}\n", i + 1, src);
    }
    s += &format!("<|user|>\n{question}\n<|assistant|>\n");
    s
}

pub const NO_ANSWER_EN: &str = "The sources do not contain the answer to this question.";
/// Начало строки-цитаты перед ответом («цитата → ответ», как в RAFT, Zhang и др., 2024):
/// маленькой модели легче сначала скопировать нужную строку источника, а потом ответить.
pub const QUOTE_RU: &str = "Цитата";
pub const QUOTE_EN: &str = "Quote";
/// Длина цитаты в словах: строка источника вокруг ответа.
const QUOTE_WORDS: usize = 20;
pub const NO_ANSWER_RU: &str = "В источниках нет ответа на этот вопрос.";

// ---------------------------------------------------------------------------
// сжатие источника
// ---------------------------------------------------------------------------

const STOPWORDS: &[&str] = &[
    "what", "is", "the", "a", "an", "of", "in", "does", "do", "did", "who", "whom", "says", "say", "said",
    "how", "much", "many", "which", "where", "when", "was", "were", "to", "and", "for", "about", "happens",
    "has", "have", "from", "it", "this", "that", "with", "s", "are", "be", "belong", "summarize", "tell",
    "me", "you", "i", "on", "at", "or", "by", "as", "long", "been",
];

/// Слова вопроса о сцене целиком («что происходит в …», «summarize …»).
pub const SCENE_WORDS: &[&str] =
    &["happens", "happen", "happened", "summarize", "summary", "about", "происходит", "перескажи", "пересказ", "сцена", "сцене"];

/// Вопрос «кто такой X» («Who is X?», «Кто такая X?», «Расскажи про X»): ответ — описание
/// из раздела [Profile] досье. «Кто говорит …» и «Who says …» — не он.
pub fn asks_who_is(query: &str) -> bool {
    let w: Vec<String> = words(query).collect();
    let has = |x: &str| w.iter().any(|v| v == x);
    if has("says") || has("said") || has("говорит") || has("сказал") {
        return false;
    }
    has("такой") || has("такая") || has("расскажи") || has("profile") || (has("who") && (has("is") || has("was")))
        || (has("tell") && has("about")) || has("персонаж") || has("персонаже") || has("известно") || has("кто")
}

/// Слова вопроса, которые в источнике пишутся иначе: «How tall» ищет строку [Height].
pub const EXPANSIONS: &[(&str, &[&str])] = &[
    ("tall", &["height"]),
    ("born", &["birth"]),
    ("birthday", &["birth", "date"]),
    ("from", &["birth", "place"]),
    ("fighting", &["combat", "experience"]),
    ("male", &["gender"]),
    ("female", &["gender"]),
    ("man", &["gender"]),
    ("woman", &["gender"]),
    ("boy", &["gender"]),
    ("girl", &["gender"]),
    ("celebrate", &["birth", "date"]),
    ("organization", &["faction"]),
    ("organisation", &["faction"]),
    ("affiliation", &["faction"]),
    ("affiliated", &["faction"]),
    ("belong", &["faction"]),
];

fn words(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase)
}

/// Оставляет заголовок фрагмента (первую строку) и строки, больше всего похожие на запрос,
/// в исходном порядке, не больше `max_words` слов. Если похожих строк нет — первые строки.
pub fn compress(query: &str, chunk: &str, max_words: usize) -> String {
    let mut lines = chunk.lines();
    let heading = lines.next().unwrap_or("").to_string();
    let lines: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).collect();
    let mut terms: HashSet<String> = HashSet::new();
    for w in words(query) {
        if let Some((_, extra)) = EXPANSIONS.iter().find(|(k, _)| *k == w) {
            terms.extend(extra.iter().map(|e| e.to_string()));
        }
        if !STOPWORDS.contains(&w.as_str()) {
            terms.insert(w);
        }
    }

    let score = |l: &str| words(l).collect::<HashSet<_>>().intersection(&terms).count();
    let mut order: Vec<usize> = (0..lines.len()).collect();
    // сначала самые похожие строки; при равенстве — более ранние
    order.sort_by_key(|&i| (std::cmp::Reverse(score(lines[i])), i));

    let mut keep = vec![false; lines.len()];
    let mut budget = max_words;
    // вопрос о сцене: краткое содержание (первая строка первого куска) остаётся всегда —
    // слов вопроса в нём обычно нет, и раньше оно выбрасывалось, а ответа без него нет
    let summary_first = !is_dossier(&heading)
        && lines.first().is_some_and(|l| !is_dialogue(l) && l.split_whitespace().count() >= 8)
        && words(query).any(|w| SCENE_WORDS.contains(&w.as_str()));
    // у модуля, врага и лора первая строка — описание: ответ на вопрос о них только в ней
    let summary_first = summary_first
        || ((heading.starts_with("Module: ")
            || heading.starts_with("Enemy: ")
            || heading.starts_with("Terra: ")
            || heading.starts_with("Lore: ")
            || heading.starts_with("Location: ")
            || heading.starts_with("Faction: "))
            && !lines.is_empty());
    if summary_first {
        keep[0] = true;
        budget = budget.saturating_sub(lines[0].split_whitespace().count());
    }
    // для лора и локаций строка после [Overview]
    if let Some(pos) = lines.iter().position(|l| l.trim() == "[Overview]" || l.trim() == "[Обзор]") {
        if pos + 1 < lines.len() {
            keep[pos + 1] = true;
            budget = budget.saturating_sub(lines[pos + 1].split_whitespace().count());
        }
    }
    // вопрос «кто такой»: описание из [Profile] досье (строка после заголовка раздела) остаётся
    // всегда — слов вопроса в нём тоже нет; у карточки персонажа — ещё и начало [Background].
    // Если первая строка раздела — цитата в кавычках ("..."), сохраняем обе строки.
    if is_dossier(&heading) && asks_who_is(query) {
        for section in ["[Profile]", "[Background]", "[Профиль]", "[Биография]"] {
            if let Some(p) = lines.iter().position(|l| l.trim() == section).map(|p| p + 1).filter(|&p| p < lines.len()) {
                keep[p] = true;
                budget = budget.saturating_sub(lines[p].split_whitespace().count());
                if lines[p].trim().starts_with('"') && p + 1 < lines.len() {
                    keep[p + 1] = true;
                    budget = budget.saturating_sub(lines[p + 1].split_whitespace().count());
                }
            }
        }
    }
    // вопрос о цитате (who_said): строка с цитатой обязательно остаётся в источнике
    if let Some(q_text) = crate::rerank::quoted(query) {
        let q_words: HashSet<String> = words(q_text).collect();
        if !q_words.is_empty() {
            if let Some(pos) = lines.iter().position(|l| {
                let lw: HashSet<String> = words(l).collect();
                let overlap = q_words.intersection(&lw).count();
                overlap >= 3 || (overlap > 0 && overlap * 2 >= q_words.len())
            }) {
                keep[pos] = true;
                budget = budget.saturating_sub(lines[pos].split_whitespace().count());
            }
        }
    }
    for &i in &order {
        let w = lines[i].split_whitespace().count();
        if !keep[i] && w <= budget {
            keep[i] = true;
            budget -= w;
        }
    }
    let body: Vec<&str> = lines.iter().zip(&keep).filter(|(_, &k)| k).map(|(l, _)| *l).collect();
    format!("{heading}\n{}", body.join("\n"))
}

// ---------------------------------------------------------------------------
// разбор документов
// ---------------------------------------------------------------------------

/// Поля из раздела [Basic Info] досье и класс из заголовка.
pub struct Operator {
    pub name: String,
    pub class: Option<String>,
    pub fields: Vec<(String, String)>,
    /// Первый фрагмент досье (тот, что найдёт поиск по вопросу о базовой информации).
    pub chunk: String,
    /// Выдуманный оператор (см. [`synthetic_operator`]).
    pub synthetic: bool,
    /// Первое предложение раздела [Profile] и фрагмент досье, где оно лежит («кто такой»).
    pub profile: Option<(String, String)>,
}

/// Досье: оператора (из игры) или карточка персонажа (биография с вики).
pub fn is_dossier(title: &str) -> bool {
    title.starts_with("Operator file")
        || title.starts_with("Character: ")
        || title.starts_with("Оператор")
        || title.starts_with("Персонаж")
}

pub fn parse_operator(doc: &Doc, chunk_cfg: &ChunkConfig) -> Option<Operator> {
    let name = doc
        .title
        .strip_prefix("Operator file: ")
        .or_else(|| doc.title.strip_prefix("Character: "))
        .or_else(|| doc.title.strip_prefix("Оператор: "))
        .or_else(|| doc.title.strip_prefix("Персонаж: "))?
        .to_string();
    let lines: Vec<&str> = doc.body.lines().map(str::trim).collect();
    let class = lines
        .first()
        .and_then(|h| h.split_once('(').map(|(_, r)| r))
        .and_then(|r| r.split([',', ')']).next())
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map(String::from);

    let start = lines
        .iter()
        .position(|l| *l == "[Basic Info]" || *l == "[Основная информация]");
    let mut fields = Vec::new();
    if let Some(start) = start {
        let mut i = start + 1;
        while i < lines.len() {
            let l = lines[i];
            let Some((key, rest)) = l.strip_prefix('[').and_then(|r| r.split_once(']')) else {
                i += 1;
                continue;
            };
            let mut value = rest.trim().to_string();
            if value.is_empty() {
                match lines.get(i + 1) {
                    // значение на следующей строке, как у [Infection Status]
                    Some(n) if !n.is_empty() && !n.starts_with('[') => {
                        value = n.to_string();
                        i += 1;
                    }
                    // за пустым [Ключом] сразу идут поля — это заголовок следующего раздела
                    _ => break,
                }
            }
            if !value.is_empty() && !value.contains('■') {
                fields.push((key.to_string(), value));
            }
            i += 1;
        }
    }
    let chunks = chunk_document(&doc.title, &doc.body, chunk_cfg);
    let chunk = chunks.first()?.clone();

    // Описание: строка после [Profile], [Background], [Профиль], [Биография] или [Intel File 1]
    let profile = {
        let mut found = None;
        for sec in ["[Profile]", "[Профиль]", "[Background]", "[Биография]", "[Intel File 1]"] {
            if let Some(p) = lines.iter().position(|l| *l == sec) {
                let mut curr = p + 1;
                while curr < lines.len() && (lines[curr] == "..." || (lines[curr].starts_with('[') && !lines[curr].ends_with(']'))) {
                    curr += 1;
                }
                if let Some(line) = lines.get(curr) {
                    if !line.is_empty() && !line.starts_with('[') {
                        let clean = line.trim_matches('"').trim();
                        let first = clean.split_inclusive(". ").next().unwrap_or(clean).trim();
                        let sentence = if first.split_whitespace().count() >= 5 && first.split_whitespace().count() <= 40 {
                            first.to_string()
                        } else if clean.split_whitespace().count() >= 5 && clean.split_whitespace().count() <= 45 {
                            clean.to_string()
                        } else {
                            continue;
                        };
                        if let Some(ch) = chunks.iter().find(|c| c.contains(&sentence) || c.contains(*line)) {
                            found = Some((sentence, ch.clone()));
                            break;
                        }
                    }
                }
            }
        }
        found
    };
    Some(Operator { name, class, fields, chunk, synthetic: false, profile })
}

const SYLLABLES: &[&str] = &[
    "ka", "ra", "vel", "mi", "to", "sun", "dor", "ae", "li", "qu", "zen", "fa", "ro", "ith", "sha", "no", "bel", "ix",
    "tar", "en", "gri", "mo", "lys", "ul", "che", "va", "orn", "pi", "das", "we",
];

/// Случайное имя вроде «Velkora» или кода «7K».
fn fake_name(rng: &mut Rng) -> String {
    if rng.next_f32() < 0.15 {
        let letter = (b'A' + rng.gen_range(26) as u8) as char;
        return format!("{}{}{letter}", 1 + rng.gen_range(9), rng.gen_range(10));
    }
    let n = 2 + rng.gen_range(2);
    let mut name: String = (0..n).map(|_| SYLLABLES[rng.gen_range(SYLLABLES.len())]).collect();
    name[..1].make_ascii_uppercase();
    name
}

/// Выдуманный оператор: досье `base` с новым именем, а значения полей и класс взяты
/// у случайных других операторов. Ответ на вопрос о нём нельзя вспомнить — только
/// прочитать в источнике, поэтому такие примеры учат модель копировать, а не угадывать.
pub fn synthetic_operator(base: &Operator, all: &[Operator], rng: &mut Rng) -> Operator {
    let name = fake_name(rng);
    let mut donor = |pick: &dyn Fn(&Operator) -> Option<String>| {
        (0..20).find_map(|_| pick(&all[rng.gen_range(all.len())]))
    };
    let class = base.class.as_ref().and(donor(&|o| o.class.clone()));
    let fields: Vec<(String, String)> = base
        .fields
        .iter()
        .map(|(k, v)| {
            let new = donor(&|o| o.fields.iter().find(|(k2, _)| k2 == k).map(|(_, v2)| v2.clone()));
            (k.clone(), new.unwrap_or_else(|| v.clone()))
        })
        .collect();

    let mut lines: Vec<String> = Vec::new();
    for (i, line) in base.chunk.lines().enumerate() {
        let mut line = line.replace(&base.name, &name);
        if i < 2 {
            if let (Some(old), Some(new)) = (&base.class, &class) {
                line = line.replacen(&format!("({old}"), &format!("({new}"), 1);
            }
        }
        if let Some((key, _)) = line.strip_prefix('[').and_then(|r| r.split_once(']')) {
            if let Some((_, v)) = fields.iter().find(|(k, _)| k == key) {
                if key != "Code Name" && !line.trim_end().ends_with(']') {
                    line = format!("[{key}] {v}");
                }
            }
        }
        lines.push(line);
    }
    let fields = fields
        .into_iter()
        .map(|(k, v)| if k == "Code Name" { (k, name.clone()) } else { (k, v) })
        .collect();
    Operator { name, class, fields, chunk: lines.join("\n"), synthetic: true, profile: None }
}

/// Сцена: название без группы, краткое содержание и фрагменты.
pub struct Scene {
    pub title: String,
    /// «0-1 Collapse (Before Operation)» — как сцену назовёт человек.
    pub short: String,
    pub summary: Option<String>,
    pub chunks: Vec<String>,
}

pub fn parse_scene(doc: &Doc, chunk_cfg: &ChunkConfig) -> Scene {
    let short = doc.title.split_once(" — ").map_or(doc.title.as_str(), |(_, r)| r).to_string();
    // tl-data кладёт краткое содержание сразу после заголовка, одной строкой без «Имя: »
    let summary = doc
        .body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .nth(1)
        .filter(|l| !is_dialogue(l) && l.split_whitespace().count() >= 8)
        .map(String::from);
    Scene { title: doc.title.clone(), short, summary, chunks: chunk_document(&doc.title, &doc.body, chunk_cfg) }
}

/// «Amiya: Doctor...» -> Some(("Amiya", "Doctor...")). Говорящий — до трёх слов.
fn dialogue(line: &str) -> Option<(&str, &str)> {
    let (who, text) = line.split_once(": ")?;
    (!who.is_empty() && who.split_whitespace().count() <= 3 && !who.contains('[')).then_some((who, text))
}

fn is_dialogue(line: &str) -> bool {
    dialogue(line).is_some()
}

// ---------------------------------------------------------------------------
// шаблоны
// ---------------------------------------------------------------------------

/// Вопросы и ответы для поля досье: (поле, вопросы EN, вопросы RU, ответ EN, ответ RU).
/// В ответе `{n}` — имя, `{v}` — значение, `{i}` — номер источника.
/// Имя в ответе стоит после пробела, как и в вопросе: в начале строки BPE разбил бы его
/// на другие токены (`12F` -> "1"… вместо " 1"…), и его нельзя было бы просто скопировать.
#[allow(clippy::type_complexity)]
const FIELD_TEMPLATES: &[(&str, &[&str], &[&str], &str, &str)] = &[
    (
        "Race",
        &["What is {n}'s race?", "What race is {n}?", "What is the race of {n}?", "Which race does {n} belong to?", "What kind of people is {n} from?", "{n} is of which race?"],
        &["Какая раса у {n}?", "К какой расе относится {n}?", "{n} — какой расы?", "Какой расы {n}?", "Кто {n} по происхождению?", "Кто по расе {n}?"],
        "The race of {n} is {v} [{i}].",
        "Раса {n}: {v} [{i}].",
    ),
    (
        "Place of Birth",
        &["Where was {n} born?", "What is {n}'s place of birth?", "Where is {n} from?", "Where does {n} come from?", "What is {n}'s homeland?", "Which country is {n} originally from?"],
        &["Где родина {n}?", "Какое место рождения у {n}?", "Откуда родом {n}?", "Откуда {n} родом?", "Где появился на свет {n}?", "Какая страна — родина {n}?"],
        "The place of birth of {n} is {v} [{i}].",
        "Место рождения {n}: {v} [{i}].",
    ),
    (
        "Date of Birth",
        &["When is {n}'s birthday?", "What is {n}'s date of birth?", "When was {n} born?", "On which day is {n}'s birthday?", "What day was {n} born on?"],
        &["Когда день рождения у {n}?", "Какая дата рождения у {n}?", "В какой день родился {n}?", "Дата рождения {n}?", "Когда {n} отмечает день рождения?"],
        "The birthday of {n} is {v} [{i}].",
        "День рождения {n}: {v} [{i}].",
    ),
    (
        "Height",
        &["How tall is {n}?", "What is {n}'s height?", "What is the height of {n}?", "How many centimeters tall is {n}?", "What height does {n} stand at?"],
        &["Какой рост у {n}?", "Сколько ростом {n}?", "Каков рост {n}?", "Насколько высок(а) {n}?", "Какого роста {n}?", "Какой высоты {n}?", "Сколько сантиметров рост у {n}?"],
        "The height of {n} is {v} [{i}].",
        "Рост {n}: {v} [{i}].",
    ),
    (
        "Combat Experience",
        &["How much combat experience does {n} have?", "How long has {n} been fighting?", "How many years of combat experience does {n} have?", "How experienced in battle is {n}?"],
        &["Какой боевой опыт у {n}?", "Сколько лет боевого опыта у {n}?", "Сколько у {n} опыта в бою?", "Сколько лет {n} сражается?", "Как долго {n} воюет?", "Насколько опытен в бою {n}?"],
        "The combat experience of {n} is {v} [{i}].",
        "Боевой опыт {n}: {v} [{i}].",
    ),
    (
        "Gender",
        &["What is {n}'s gender?", "Is {n} male or female?", "What sex is {n}?", "Is {n} a boy or a girl?"],
        &["Какой пол у {n}?", "Какого пола {n}?", "{n} — парень или девушка?", "{n} мужского или женского пола?"],
        "The gender of {n} is {v} [{i}].",
        "Пол {n}: {v} [{i}].",
    ),
];

pub fn russian_class(c: &str) -> &str {
    match c {
        "Caster" => "Кастер",
        "Guard" => "Гвардеец",
        "Sniper" => "Снайпер",
        "Defender" => "Защитник",
        "Medic" => "Медик",
        "Supporter" => "Поддержка",
        "Vanguard" => "Авангард",
        "Specialist" => "Специалист",
        _ => c,
    }
}

pub fn field_matches(canonical: &str, k: &str) -> bool {
    k.eq_ignore_ascii_case(canonical)
        || match canonical {
            "Race" => k == "Раса",
            "Place of Birth" => k == "Место рождения",
            "Date of Birth" => k == "Дата рождения",
            "Height" => k == "Рост",
            "Combat Experience" => k == "Боевой опыт",
            "Gender" => k == "Пол",
            _ => false,
        }
}

const CLASS_EN: &[&str] = &["What class is {n}?", "What is {n}'s operator class?", "Which class does {n} belong to?"];
const CLASS_RU: &[&str] = &[
    "Какой класс у {n}?",
    "К какому классу относится {n}?",
    "Какой класс у оператора {n}?",
    "Какая роль у оператора {n}?",
];
const WHO_IS_EN: &[&str] = &["Who is {n}?", "Who is the operator {n}?", "Tell me about {n}."];
const WHO_IS_RU: &[&str] = &[
    "Кто {такой} {n}?",
    "Кто {такой} оператор {n}?",
    "Расскажи про {n}.",
    "Расскажи мне об операторе {n}.",
    "Что известно о {n}?",
    "Что за персонаж {n}?",
    "Кто этот персонаж — {n}?",
    "Дай информацию о {n}.",
];
const SUMMARY_EN: &[&str] = &["What happens in {s}?", "What is {s} about?", "Summarize {s}."];
const SUMMARY_RU: &[&str] = &[
    "Что происходит в {s}?",
    "О чём сцена {s}?",
    "Кратко перескажи {s}.",
    "О чём рассказывается в {s}?",
    "Что случается в главе {s}?",
];
const WHO_EN: &[&str] = &["Who says \"{q}\"?", "Who said: \"{q}\"", "Which character said: \"{q}\"?", "In {s}, who says \"{q}\"?"];
const WHO_RU: &[&str] = &["Кто говорит «{q}»?", "Чья это реплика: «{q}»?", "Чьи это слова: «{q}»?", "Кто сказал: «{q}»?", "Кто в сцене {s} говорит «{q}»?"];

fn fill(t: &str, pairs: &[(&str, &str)]) -> String {
    pairs.iter().fold(t.to_string(), |acc, (k, v)| acc.replace(k, v))
}

fn pick<'a>(rng: &mut Rng, xs: &'a [&'a str]) -> &'a str {
    xs[rng.gen_range(xs.len())]
}

// ---------------------------------------------------------------------------
// генерация
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct QaConfig {
    pub n_sources: usize,
    pub source_words: usize,
    /// Доля примеров без нужного источника.
    pub negative_rate: f32,
    /// Сколько вопросов «кто говорит» брать из одной сцены.
    pub quotes_per_scene: usize,
    /// Сколько выдуманных операторов добавить (см. [`synthetic_operator`]).
    pub synthetic: usize,
    pub langs: Vec<&'static str>,
    pub chunk: ChunkConfig,
    /// Русский вопрос — по-английски с пометкой языка ответа: «[ru] What is Amiya's race?».
    /// Так модель видит вопрос, когда перед ней переводчик (`tl_rag::translate`); ответ —
    /// по-прежнему русский.
    pub ru_as_en: bool,
}

/// Пометка языка ответа перед переведённым вопросом.
pub fn lang_mark(lang: &str, question_en: &str) -> String {
    format!("[{lang}] {question_en}")
}

impl Default for QaConfig {
    fn default() -> Self {
        QaConfig {
            n_sources: 3,
            source_words: 45,
            negative_rate: 0.15,
            quotes_per_scene: 2,
            synthetic: 0,
            langs: vec!["en", "ru"],
            chunk: ChunkConfig::default(),
            ru_as_en: false,
        }
    }
}

/// Черновик примера: вопрос на английском нужен для сжатия источников
/// (поиск и сжатие работают по английским словам), вопрос на нужном языке — для модели.
/// Название `name` в вопросе — в половине случаев в кавычках («…» по-русски, "…" по-английски):
/// так его часто пишут люди, и кавычки не должны значить «вопрос о реплике».
fn maybe_quote(question: &str, name: &str, lang: &str, rng: &mut Rng) -> String {
    if name.is_empty() || rng.gen_range(2) == 0 {
        return question.to_string();
    }
    let quoted = if lang == "ru" { format!("«{name}»") } else { format!("\"{name}\"") };
    question.replacen(name, &quoted, 1)
}

impl Draft {
    /// Тот же вопрос по-английски (у русского черновика — его перевод): пары для переводчика.
    pub fn query_en(&self) -> &str {
        self.query_en.strip_suffix(" profile").unwrap_or(&self.query_en)
    }
}

pub struct Draft {
    pub kind: String,
    pub lang: &'static str,
    pub entity: String,
    query_en: String,
    pub question: String,
    /// Ответ с `{i}` на месте номера источника.
    pub answer: String,
    gold_chunk: String,
    /// Что обязано остаться в сжатом нужном источнике (значение поля, реплика...).
    pub must_contain: String,
    /// Откуда брать отвлекающие источники.
    pool: Pool,
}

#[derive(Clone, Copy)]
enum Pool {
    Operators,
    Summaries,
    Lines,
}

/// Доля примеров, где отвлекающие источники любого вида (досье, сцены, реплики).
const MIXED_DISTRACTORS: f32 = 0.5;

pub fn generate(docs: &[Doc], cfg: &QaConfig, rng: &mut Rng) -> Vec<QaExample> {
    generate_mixed(docs, cfg, rng, &mut |_, _| None)
}

/// Как [`generate`], но каждый черновик сначала предлагается `retrieve`: если он вернёт
/// `Some`, пример собран им (например, из настоящего поиска, см. [`assemble_retrieved`];
/// `Some(None)` — выбросить), иначе — из случайных отвлекающих источников.
#[allow(clippy::type_complexity)]
pub fn generate_mixed(
    docs: &[Doc],
    cfg: &QaConfig,
    rng: &mut Rng,
    retrieve: &mut dyn FnMut(&Draft, &mut Rng) -> Option<Option<QaExample>>,
) -> Vec<QaExample> {
    let mut operators: Vec<Operator> =
        docs.iter().filter(|d| d.kind == "operator_file" || d.kind == "character").filter_map(|d| parse_operator(d, &cfg.chunk)).collect();
    let real = operators.len();
    for _ in 0..if real > 1 { cfg.synthetic } else { 0 } {
        let fake = synthetic_operator(&operators[rng.gen_range(real)], &operators[..real], rng);
        operators.push(fake);
    }
    let scenes: Vec<Scene> = docs.iter().filter(|d| d.kind == "story").map(|d| parse_scene(d, &cfg.chunk)).collect();

    // пулы отвлекающих источников: (сущность, фрагмент)
    let op_pool: Vec<(&str, &str)> = operators[..real].iter().map(|o| (o.name.as_str(), o.chunk.as_str())).collect();
    let sum_pool: Vec<(&str, &str)> = scenes
        .iter()
        .filter(|s| s.summary.is_some())
        .filter_map(|s| s.chunks.first().map(|c| (s.title.as_str(), c.as_str())))
        .collect();
    let line_pool: Vec<(&str, &str)> =
        scenes.iter().flat_map(|s| s.chunks.iter().map(move |c| (s.title.as_str(), c.as_str()))).collect();
    // всё вперемешку: иначе тип вопроса угадывается по виду источников (досье рядом только
    // с вопросами о досье, сцены — только с вопросами о сценах), и модель не читает вопрос
    let mixed_pool: Vec<(&str, &str)> = op_pool.iter().chain(&sum_pool).chain(&line_pool).copied().collect();

    let mut drafts = Vec::new();
    for op in &operators {
        let n = op.name.as_str();
        let mut facts: Vec<(&str, &[&str], &[&str], String, String, String)> = Vec::new();
        for (field, en_q, ru_q, en_a, ru_a) in FIELD_TEMPLATES {
            if let Some((k, v)) = op.fields.iter().find(|(k, _)| field_matches(field, k)) {
                let en = fill(en_a, &[("{n}", n), ("{v}", v)]);
                let ru = fill(ru_a, &[("{n}", n), ("{v}", &russian_value(v))]);
                let must = if op.chunk.contains(&format!("[{k}]")) {
                    format!("[{k}] {v}")
                } else {
                    v.clone()
                };
                facts.push((field, en_q, ru_q, en, ru, must));
            }
        }
        if let Some(c) = &op.class {
            let c_ru = russian_class(c);
            let (en, ru) = (format!("The class of {n} is {c} [{{i}}]."), format!("Класс {n}: {c_ru} [{{i}}]."));
            facts.push(("Class", CLASS_EN, CLASS_RU, en, ru, format!("({c}")));
        }
        if let (Some((sentence, chunk)), false) = (&op.profile, op.synthetic) {
            // «кто такой/такая» — по полю [Gender]
            let female = op.fields.iter().any(|(k, v)| {
                (k == "Gender" || k == "Пол") && (v == "Female" || v == "женский" || v == "Женский")
            });
            let tak = if female { "такая" } else { "такой" };
            let class_en = op.class.as_ref().map_or(String::new(), |c| format!(" ({c})"));
            let class_ru = op.class.as_ref().map_or(String::new(), |c| format!(" ({})", russian_class(c)));
            let query_en = fill(pick(rng, WHO_IS_EN), &[("{n}", n)]);
            for &lang in &cfg.langs {
                let (question, answer) = match lang {
                    "ru" => (
                        fill(pick(rng, WHO_IS_RU), &[("{n}", n), ("{такой}", tak)]),
                        format!("{n}{class_ru} — {sentence} [{{i}}]"),
                    ),
                    _ => (fill(pick(rng, WHO_IS_EN), &[("{n}", n)]), format!("{n}{class_en}: {sentence} [{{i}}]")),
                };
                drafts.push(Draft {
                    kind: "who_is".into(),
                    lang,
                    entity: op.name.clone(),
                    query_en: format!("{query_en} profile"),
                    question,
                    answer,
                    gold_chunk: chunk.clone(),
                    must_contain: sentence.clone(),
                    pool: Pool::Operators,
                });
            }
        }
        for (field, en_q, ru_q, en_a, ru_a, must) in facts {
            let query_en = fill(pick(rng, en_q), &[("{n}", n)]);
            for &lang in &cfg.langs {
                let (question, answer) = match lang {
                    "ru" => (fill(pick(rng, ru_q), &[("{n}", n)]), ru_a.clone()),
                    _ => (fill(pick(rng, en_q), &[("{n}", n)]), en_a.clone()),
                };
                let prefix = if op.synthetic { "synth" } else { "field" };
                drafts.push(Draft {
                    kind: format!("{prefix}:{}", field.to_lowercase().replace(' ', "_")),
                    lang,
                    entity: op.name.clone(),
                    query_en: query_en.clone(),
                    question,
                    answer,
                    gold_chunk: op.chunk.clone(),
                    must_contain: must.clone(),
                    pool: Pool::Operators,
                });
            }
        }
    }

    for sc in &scenes {
        let s = sc.short.as_str();
        if let (Some(summary), Some(first)) = (&sc.summary, sc.chunks.first()) {
            let query_en = fill(pick(rng, SUMMARY_EN), &[("{s}", s)]);
            for &lang in &cfg.langs {
                let (question, answer) = match lang {
                    "ru" => (fill(pick(rng, SUMMARY_RU), &[("{s}", s)]), format!("Кратко: {summary} [{{i}}]")),
                    _ => (fill(pick(rng, SUMMARY_EN), &[("{s}", s)]), format!("{summary} [{{i}}]")),
                };
                drafts.push(Draft {
                    kind: "summary".into(),
                    lang,
                    entity: sc.title.clone(),
                    query_en: query_en.clone(),
                    question,
                    answer,
                    gold_chunk: first.clone(),
                    must_contain: summary.clone(),
                    pool: Pool::Summaries,
                });
            }
        }

        // реплики средней длины с понятным говорящим
        let mut quotes: Vec<(&str, &str, &str)> = Vec::new(); // (говорящий, текст, фрагмент)
        for chunk in &sc.chunks {
            for line in chunk.lines().skip(1) {
                if let Some((who, text)) = dialogue(line) {
                    let w = text.split_whitespace().count();
                    if (6..=20).contains(&w) && who != "Doctor" && !who.contains('?') {
                        quotes.push((who, text, chunk));
                    }
                }
            }
        }
        for _ in 0..cfg.quotes_per_scene.min(quotes.len()) {
            let (who, text, chunk) = quotes.swap_remove(rng.gen_range(quotes.len()));
            let query_en = fill(WHO_EN[0], &[("{q}", text)]);
            for &lang in &cfg.langs {
                let (question, answer) = match lang {
                    "ru" => (fill(pick(rng, WHO_RU), &[("{q}", text), ("{s}", s)]), format!("Это говорит {who} [{{i}}].")),
                    _ => (fill(pick(rng, WHO_EN), &[("{q}", text), ("{s}", s)]), format!("{who} says this [{{i}}].")),
                };
                drafts.push(Draft {
                    kind: "who_said".into(),
                    lang,
                    entity: sc.title.clone(),
                    query_en: query_en.clone(),
                    question,
                    answer,
                    gold_chunk: chunk.to_string(),
                    must_contain: format!("{who}: {text}"),
                    pool: Pool::Lines,
                });
            }
        }
    }

    // навыки и фракция: «Что делает навык S оператора X?» — описание навыка; «К какой фракции
    // относится X?» — строка [Faction] (как поле досье, с цитатой)
    for d in docs.iter().filter(|d| d.kind == "operator_skills") {
        let n = d.title.strip_prefix("Skills and talents: ").unwrap_or(&d.title).to_string();
        let Some(chunk) = chunk_document(&d.title, &d.body, &cfg.chunk).into_iter().next() else { continue };
        // (вид, EN, RU, ответ EN, RU, must, название — его иногда берут в кавычки)
        let mut facts: Vec<(String, Vec<String>, Vec<String>, String, String, String, String)> = Vec::new();
        for line in d.body.lines() {
            if let Some(f) = line.strip_prefix("[Faction] ") {
                facts.push((
                    "field:faction".into(),
                    vec![format!("What faction does {n} belong to?"), format!("Which faction is {n} from?"), format!("What group is {n} affiliated with?"), format!("Who does {n} work for?")],
                    vec![format!("К какой фракции относится {n}?"), format!("Из какой фракции {n}?"), format!("В какой группировке {n}?"), format!("На кого работает {n}?")],
                    format!("{n} belongs to {f} [{{i}}]."),
                    format!("Фракция {n}: {f} [{{i}}]."),
                    line.to_string(),
                    String::new(),
                ));
            } else if let Some((sn, sd)) = line.strip_prefix("[Skill] ").and_then(|r| r.split_once(": ")) {
                if !(4..=45).contains(&sd.split_whitespace().count()) {
                    continue;
                }
                facts.push((
                    "skill".into(),
                    vec![format!("What does {n}'s skill {sn} do?"), format!("Describe the skill {sn} of {n}.")],
                    vec![format!("Что делает навык {sn} оператора {n}?"), format!("Как работает навык {sn} у {n}?")],
                    format!("{sd} [{{i}}]"),
                    format!("Кратко: {sd} [{{i}}]"),
                    sd.to_string(),
                    sn.to_string(),
                ));
            }
        }
        for (kind, en_q, ru_q, en_a, ru_a, must, name) in facts {
            let query_en = en_q[rng.gen_range(en_q.len())].clone();
            for &lang in &cfg.langs {
                let (question, answer) = match lang {
                    "ru" => (ru_q[rng.gen_range(ru_q.len())].clone(), ru_a.clone()),
                    _ => (en_q[rng.gen_range(en_q.len())].clone(), en_a.clone()),
                };
                let question = maybe_quote(&question, &name, lang, rng);
                drafts.push(Draft {
                    kind: kind.clone(),
                    lang,
                    entity: n.clone(),
                    query_en: query_en.clone(),
                    question,
                    answer,
                    gold_chunk: chunk.clone(),
                    must_contain: must.clone(),
                    pool: Pool::Operators,
                });
            }
        }
    }

    // модули и враги: «О чём модуль M оператора X?», «Что известно о враге E?» — ответ: первое
    // предложение описания (первая строка документа после заголовка)
    let mut seen_enemies: HashSet<String> = HashSet::new();
    for d in docs.iter().filter(|d| d.kind == "module" || d.kind == "enemy") {
        let Some(desc) = d.body.lines().skip(1).map(str::trim).find(|l| !l.is_empty()) else { continue };
        let sentence = desc.split_inclusive(". ").next().unwrap_or(desc).trim().to_string();
        if !(6..=45).contains(&sentence.split_whitespace().count()) {
            continue;
        }
        let Some(chunk) = chunk_document(&d.title, &d.body, &cfg.chunk).into_iter().next() else { continue };
        let (en_q, ru_q, name) = if d.kind == "module" {
            // «Module: M (X)»
            let rest = d.title.strip_prefix("Module: ").unwrap_or(&d.title);
            let (m, op) = rest.rsplit_once(" (").map_or((rest, ""), |(m, o)| (m, o.trim_end_matches(')')));
            (
                vec![
                    format!("What is {op}'s module {m} about?"),
                    format!("Tell me about the module {m} of {op}."),
                    format!("What story does {op}'s module {m} tell?"),
                    format!("Summarize the module {m} of {op}."),
                ],
                vec![
                    format!("О чём модуль {m} оператора {op}?"),
                    format!("Что рассказывает модуль {m} оператора {op}?"),
                    format!("Какая история у модуля {m} оператора {op}?"),
                    format!("Перескажи модуль {m} оператора {op}."),
                ],
                m.to_string(),
            )
        } else {
            let e = d.title.strip_prefix("Enemy: ").unwrap_or(&d.title).to_string();
            // у врага бывает несколько вариантов с тем же именем — один вопрос
            if !seen_enemies.insert(e.clone()) {
                continue;
            }
            (
                vec![
                    format!("What is the enemy {e}?"),
                    format!("Tell me about the enemy {e}."),
                    format!("Describe the enemy {e}."),
                    format!("What kind of enemy is {e}?"),
                ],
                vec![
                    format!("Что известно о враге {e}?"),
                    format!("Кто такой враг {e}?"),
                    format!("Опиши врага {e}."),
                    format!("Что за противник {e}?"),
                ],
                e,
            )
        };
        let query_en = en_q[rng.gen_range(en_q.len())].clone();
        for &lang in &cfg.langs {
            let (question, answer) = match lang {
                "ru" => (ru_q[rng.gen_range(ru_q.len())].clone(), format!("Кратко: {sentence} [{{i}}]")),
                _ => (en_q[rng.gen_range(en_q.len())].clone(), format!("{sentence} [{{i}}]")),
            };
            let question = maybe_quote(&question, &name, lang, rng);
            drafts.push(Draft {
                kind: d.kind.clone(),
                lang,
                entity: d.title.clone(),
                query_en: query_en.clone(),
                question,
                answer,
                gold_chunk: chunk.clone(),
                must_contain: sentence.clone(),
                pool: Pool::Summaries,
            });
        }
    }

    if cfg.ru_as_en {
        for d in drafts.iter_mut().filter(|d| d.lang == "ru") {
            // «Кто в сцене S говорит …» по-английски записан без сцены — такой остаётся русским
            if d.kind == "who_said" && d.question.contains("сцен") {
                continue;
            }
            d.question = lang_mark("ru", d.query_en());
        }
    }
    let n_drafts = drafts.len();
    let mut dropped: std::collections::BTreeMap<String, usize> = Default::default();
    let examples: Vec<QaExample> = drafts
        .into_iter()
        .filter_map(|d| {
            let kind = d.kind.clone();
            // что делать с черновиком, решил вызывающий (в том числе выбросить) — не считаем
            if let Some(ex) = retrieve(&d, rng) {
                return ex;
            }
            let pool = match d.pool {
                _ if rng.next_f32() < MIXED_DISTRACTORS => &mixed_pool,
                Pool::Operators => &op_pool,
                Pool::Summaries => &sum_pool,
                Pool::Lines => &line_pool,
            };
            let ex = assemble(d, pool, cfg, rng);
            if ex.is_none() {
                *dropped.entry(kind).or_default() += 1;
            }
            ex
        })
        .collect();
    if !dropped.is_empty() {
        let n = dropped.values().sum::<usize>();
        eprintln!("qa: dropped {n} of {n_drafts} drafts whose answer did not survive compression: {dropped:?}");
    }
    examples
}

/// Значения досье для русского ответа: пол и известные расы переводим,
/// остальное оставляем как в игре (собственные имена, места).
fn russian_value(v: &str) -> String {
    match v {
        "Female" => "женский".into(),
        "Male" => "мужской".into(),
        // Расы
        "Cautus" => "Каутус".into(),
        "Feline" => "Фелин".into(),
        "Lupo" => "Люпо".into(),
        "Vulpo" => "Вульпо".into(),
        "Perro" => "Перро".into(),
        "Ursus" => "Урсус".into(),
        "Forte" => "Форте".into(),
        "Savra" => "Савра".into(),
        "Liberi" => "Либери".into(),
        "Sankta" => "Санкта".into(),
        "Sarkaz" => "Сарказ".into(),
        "Aegir" => "Эгир".into(),
        "Anura" => "Анура".into(),
        "Archosauria" => "Архозаврия".into(),
        "Caprinae" => "Капринэ".into(),
        "Draco" => "Драко".into(),
        "Durin" => "Дурин".into(),
        "Elafia" => "Элафия".into(),
        "Kuranta" => "Куранта".into(),
        "Lung" => "Лун".into(),
        "Oni" => "Они".into(),
        "Petram" => "Петрам".into(),
        "Pilosa" => "Пилоза".into(),
        "Pythia" => "Питиа".into(),
        "Vouivre" => "Вувр".into(),
        "Zalak" => "Залак".into(),
        "Chimera" => "Химера".into(),
        _ => {
            // Compound races: "Cautus/Chimera" → "Каутус/Химера"
            if v.contains('/') {
                v.split('/').map(|p| russian_value(p.trim()).to_string())
                    .collect::<Vec<_>>().join("/")
            } else {
                v.into()
            }
        }
    }
}

/// Собирает пример. `None`, если после сжатия в нужном источнике не осталось ответа:
/// такой пример учил бы модель выдумывать.
/// Строка источника `src`, где есть `must`, — не длиннее [`QUOTE_WORDS`] слов вокруг него.
fn quote_line(src: &str, must: &str) -> Option<String> {
    let line = src.lines().map(str::trim).find(|l| l.contains(must))?;
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() <= QUOTE_WORDS {
        return Some(line.to_string());
    }
    // окно вокруг первого слова ответа
    let first = must.split_whitespace().next().unwrap_or(must);
    let at = words.iter().position(|w| w.contains(first)).unwrap_or(0);
    let start = at.saturating_sub(QUOTE_WORDS / 3).min(words.len() - QUOTE_WORDS);
    Some(words[start..start + QUOTE_WORDS].join(" "))
}

/// Ответ с цитатой: «Цитата [n]: «строка источника»» и с новой строки сам ответ. Без цитаты —
/// отказ, пересказ сцены (он сам почти копия источника) и «кто говорит»: реплика уже в вопросе,
/// а с цитатой модель переписывала верную строку и называла другое имя (medium-v9: 35 -> 20%).
pub fn with_quote(kind: &str, lang: &str, answer: String, gold: usize, source: &str, must: &str) -> String {
    if gold == 0 || kind == "summary" || kind == "who_said" || kind == "who_is" {
        return answer;
    }
    match quote_line(source, must) {
        Some(q) => {
            let prefix = if lang == "ru" { QUOTE_RU } else { QUOTE_EN };
            format!("{prefix} [{gold}]: «{q}»\n{answer}")
        }
        None => answer,
    }
}

/// Сам ответ без строки-цитаты (по нему проверяется верность и ссылка).
pub fn final_answer(text: &str) -> &str {
    let t = text.trim();
    if t.starts_with(QUOTE_RU) || t.starts_with(QUOTE_EN) {
        t.split_once('\n').map_or(t, |(_, rest)| rest.trim())
    } else {
        t
    }
}

fn assemble(d: Draft, pool: &[(&str, &str)], cfg: &QaConfig, rng: &mut Rng) -> Option<QaExample> {
    let negative = rng.next_f32() < cfg.negative_rate;
    let n_distract = if negative { cfg.n_sources } else { cfg.n_sources - 1 };

    // отвлекающие источники — о других сущностях (и не тот же фрагмент)
    let mut distract: Vec<&str> = Vec::new();
    let mut tries = 0;
    while distract.len() < n_distract && tries < 100 {
        tries += 1;
        let (entity, chunk) = pool[rng.gen_range(pool.len())];
        if entity != d.entity && chunk != d.gold_chunk && !distract.contains(&chunk) {
            distract.push(chunk);
        }
    }
    let mut sources: Vec<String> = distract.iter().map(|c| compress(&d.query_en, c, cfg.source_words)).collect();

    let (gold, answer) = if negative {
        let no = if d.lang == "ru" { NO_ANSWER_RU } else { NO_ANSWER_EN };
        (0, no.to_string())
    } else {
        let gold_src = compress(&d.query_en, &d.gold_chunk, cfg.source_words);
        if !gold_src.contains(&d.must_contain) {
            return None;
        }
        let pos = rng.gen_range(sources.len() + 1);
        let answer = d.answer.replace("{i}", &(pos + 1).to_string());
        let answer = with_quote(&d.kind, d.lang, answer, pos + 1, &gold_src, &d.must_contain);
        sources.insert(pos, gold_src);
        (pos + 1, answer)
    };
    Some(QaExample { kind: d.kind, lang: d.lang, entity: d.entity, sources, question: d.question, answer, gold })
}

/// Пример из источников, найденных настоящим поиском (как при ответе на вопрос).
/// С `shuffle` порядок источников перемешивается: иначе нужный почти всегда первый,
/// и модель учит «ссылайся на [1]» вместо «ссылайся туда, где написан ответ».
/// Нужный источник — первый, где после сжатия есть `must_contain`; если такого нет,
/// правильный ответ — «в источниках нет ответа».
pub fn assemble_retrieved(d: &Draft, question: &str, mut sources: Vec<String>, shuffle: bool, rng: &mut Rng) -> QaExample {
    if shuffle {
        for i in (1..sources.len()).rev() {
            sources.swap(i, rng.gen_range(i + 1));
        }
    }
    let gold = sources.iter().position(|s| s.contains(&d.must_contain)).map_or(0, |p| p + 1);
    let answer = match gold {
        0 if d.lang == "ru" => NO_ANSWER_RU.to_string(),
        0 => NO_ANSWER_EN.to_string(),
        g => with_quote(&d.kind, d.lang, d.answer.replace("{i}", &g.to_string()), g, &sources[g - 1], &d.must_contain),
    };
    QaExample {
        kind: d.kind.clone(),
        lang: d.lang,
        entity: d.entity.clone(),
        sources,
        question: question.to_string(),
        answer,
        gold,
    }
}

/// Делит по сущностям: все вопросы об одном персонаже или сцене попадают в одну часть.
/// Так оценка проверяет умение читать источники, а не память о конкретных ответах.
pub fn is_eval(entity: &str, every: u64) -> bool {
    stable_hash(entity).is_multiple_of(every)
}

/// FNV-1a: стабильный хэш, не зависящий от версии Rust и от порядка обработки.
pub fn stable_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(must: &str) -> Draft {
        Draft {
            kind: "field:race".into(),
            lang: "en",
            entity: "Amiya".into(),
            query_en: String::new(),
            question: "What race is Amiya?".into(),
            answer: "The race of Amiya is Cautus [{i}].".into(),
            gold_chunk: String::new(),
            must_contain: must.into(),
            pool: Pool::Operators,
        }
    }

    #[test]
    fn retrieved_example_cites_the_first_source_with_the_answer() {
        let sources = vec!["Shatterpoint: Amiya runs.".to_string(), "[Race] Cautus".into(), "[Race] Cautus again".into()];
        let ex = assemble_retrieved(&draft("[Race] Cautus"), "q", sources.clone(), false, &mut Rng::new(0));
        // сначала цитата нужной строки источника, потом ответ
        assert_eq!((ex.gold, ex.answer.as_str()), (2, "Quote [2]: «[Race] Cautus»\nThe race of Amiya is Cautus [2]."));
        assert_eq!(final_answer(&ex.answer), "The race of Amiya is Cautus [2].");
        let none = assemble_retrieved(&draft("[Race] Feline"), "q", sources.clone(), false, &mut Rng::new(0));
        assert_eq!((none.gold, none.answer.as_str()), (0, NO_ANSWER_EN));
        // при перемешивании номер следует за источником
        for seed in 0..10 {
            let ex = assemble_retrieved(&draft("[Race] Cautus"), "q", sources.clone(), true, &mut Rng::new(seed));
            assert!(ex.sources[ex.gold - 1].contains("[Race] Cautus"));
            assert!(ex.sources[..ex.gold - 1].iter().all(|s| !s.contains("[Race] Cautus")));
        }
    }

    #[test]
    fn who_is_questions_keep_the_profile_line() {
        assert!(asks_who_is("Кто такая Kal'tsit? profile"));
        assert!(asks_who_is("Who is Amiya?") && asks_who_is("Tell me about W."));
        assert!(!asks_who_is("Who says \"Hi\"?") && !asks_who_is("Кто говорит «Привет»?"));
        assert!(!asks_who_is("What race is Amiya?"));
        let chunk = "Operator file: Amiya (Caster, rhodes)\n[Basic Info]\n[Race] Cautus\n[Profile]\n\
                     The public face of Rhodes Island and its top executive.\n[Clinical Analysis]\nImaging tests";
        assert!(compress("Who is Amiya? profile", chunk, 8).contains("The public face of Rhodes Island"));
        let doc = op_doc("Amiya", "Cautus");
        let op = parse_operator(&Doc { body: format!("{}\n[Profile]\nA young leader of the island. More text.", doc.body), ..doc }, &ChunkConfig::default()).unwrap();
        assert_eq!(op.profile.unwrap().0, "A young leader of the island.");
    }

    #[test]
    fn quote_is_the_source_line_around_the_answer() {
        let long = (0..40).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ") + " [Race] Cautus tail";
        let q = quote_line(&format!("Title\n{long}"), "Cautus").unwrap();
        assert!(q.split_whitespace().count() <= QUOTE_WORDS && q.contains("Cautus"), "{q}");
        assert_eq!(with_quote("summary", "ru", "Кратко: x [1]".into(), 1, "x", "x"), "Кратко: x [1]");
        assert_eq!(with_quote("field:race", "ru", "ответ [1]".into(), 0, "x", "x"), "ответ [1]");
        assert_eq!(with_quote("who_said", "ru", "Это говорит X [1].".into(), 1, "X: y", "y"), "Это говорит X [1].");
        assert_eq!(final_answer("В источниках нет ответа."), "В источниках нет ответа.");
    }

    fn op_doc(name: &str, race: &str) -> Doc {
        Doc {
            title: format!("Operator file: {name}"),
            kind: "operator_file".into(),
            body: format!(
                "Operator file: {name} (Caster, rhodes)\nKeep going.\n\n[Basic Info]\n[Code Name] {name}\n[Gender] Female\n\
                 [Race] {race}\n[Height] 150cm\n[Infection Status]\nInfected.\n\n[Physical Exam]\n[Mobility] Standard\n\
                 [Originium Arts Assimilation]■■"
            ),
        }
    }

    fn scene_doc(title: &str) -> Doc {
        Doc {
            title: format!("Group — {title}"),
            kind: "story".into(),
            body: format!(
                "Group — {title}\n\nThe city falls and everyone must choose a side before the night is over.\n\n\
                 Amiya: We need to move before the guards arrive at the gate.\nKal'tsit: Stay close and keep your weapons ready at all times."
            ),
        }
    }

    #[test]
    fn parses_operator_fields() {
        let op = parse_operator(&op_doc("Amiya", "Cautus/Chimera"), &ChunkConfig::default()).unwrap();
        assert_eq!(op.class.as_deref(), Some("Caster"));
        let get = |k: &str| op.fields.iter().find(|(f, _)| f == k).map(|(_, v)| v.as_str());
        assert_eq!(get("Race"), Some("Cautus/Chimera"));
        assert_eq!(get("Height"), Some("150cm"));
        assert_eq!(get("Infection Status"), Some("Infected."));
        // раздел медосмотра и «■■» в поля не попадают
        assert_eq!(get("Mobility"), None);
    }

    #[test]
    fn compress_keeps_heading_and_relevant_lines() {
        let chunk = "Operator file: Amiya (Caster)\n[Code Name] Amiya\n[Gender] Female\n[Race] Cautus/Chimera\n[Height] 142cm";
        // бюджет 5 слов: две совпавшие строки (3 + 2 слова), остальное не влезает
        let c = compress("What is Amiya's race?", chunk, 5);
        assert_eq!(c, "Operator file: Amiya (Caster)\n[Code Name] Amiya\n[Race] Cautus/Chimera");
    }

    #[test]
    fn compress_keeps_the_scene_summary_for_scene_questions() {
        let chunk = "Story — GT-1 High Noon\nGrani rescues Carol from bounty hunters who hunt for the Knights' Treasures.\n\
                     ???: It burns...\nBounty Hunter: Speak up!\nCarol: I'm not telling you anything.";
        let summary = "Grani rescues Carol";
        assert!(compress("Summarize GT-1 High Noon.", chunk, 5).contains(summary));
        assert!(compress("Что происходит в GT-1 High Noon? happens", chunk, 5).contains(summary));
        // в вопросе о реплике место — для реплики
        let c = compress("Who says \"Speak up!\"? says", chunk, 4);
        assert!(c.contains("Bounty Hunter: Speak up!") && !c.contains(summary), "{c}");
    }

    #[test]
    fn compress_understands_synonyms() {
        let chunk = "Op: X\nA very long description line that takes almost the whole budget here\n[Gender] Female\n[Height] 150cm";
        assert!(compress("How tall is X?", chunk, 3).contains("[Height] 150cm"));
    }

    #[test]
    fn examples_cite_the_right_source() {
        let docs = vec![
            op_doc("Amiya", "Cautus/Chimera"),
            op_doc("Exusiai", "Sankta"),
            op_doc("Texas", "Vouivre"),
            op_doc("Lappland", "Lupo"),
            scene_doc("1-1 First Step"),
            scene_doc("1-2 Second Step"),
            scene_doc("1-3 Third Step"),
            scene_doc("1-4 Fourth Step"),
        ];
        let cfg = QaConfig { negative_rate: 0.3, ..QaConfig::default() };
        let ex = generate(&docs, &cfg, &mut Rng::new(1));
        assert!(ex.iter().any(|e| e.kind == "field:race"));
        assert!(ex.iter().any(|e| e.kind == "summary"));
        assert!(ex.iter().any(|e| e.kind == "who_said"));
        assert!(ex.iter().any(|e| e.gold == 0) && ex.iter().any(|e| e.gold > 0));

        for e in &ex {
            assert_eq!(e.sources.len(), 3, "{e:?}");
            if e.gold == 0 {
                assert!(e.answer == NO_ANSWER_EN || e.answer == NO_ANSWER_RU);
                // среди источников нет ничего о спрашиваемой сущности
                assert!(e.sources.iter().all(|s| !s.lines().next().unwrap().contains(e.entity.as_str())), "{e:?}");
            } else {
                assert!(e.answer.contains(&format!("[{}]", e.gold)), "{e:?}");
                assert!(e.sources[e.gold - 1].lines().next().unwrap().contains(e.entity.split(" — ").next().unwrap()));
            }
        }
        let race = ex.iter().find(|e| e.kind == "field:race" && e.gold > 0 && e.lang == "en").unwrap();
        let value = race.answer.split(" is ").nth(1).unwrap().split(" [").next().unwrap();
        assert!(race.sources[race.gold - 1].contains(value), "{race:?}");

        // тип вопроса не угадывается по виду источников: рядом с вопросами о досье бывают
        // сцены, рядом с вопросами о репликах — досье
        let is_story = |src: &String| !src.starts_with("Operator file");
        assert!(ex.iter().any(|e| e.kind.starts_with("field") && e.sources.iter().any(is_story)));
        assert!(ex.iter().any(|e| e.kind == "who_said" && !e.sources.iter().all(is_story)));
    }

    #[test]
    fn split_is_stable_and_by_entity() {
        assert_eq!(is_eval("Amiya", 20), is_eval("Amiya", 20));
        let n = (0..1000).filter(|i| is_eval(&format!("entity {i}"), 20)).count();
        assert!((25..80).contains(&n), "{n} of 1000 in eval");
    }

    #[test]
    fn synthetic_operator_gets_new_name_and_borrowed_values() {
        let cfg = ChunkConfig::default();
        let ops: Vec<Operator> = [("Amiya", "Cautus/Chimera"), ("Texas", "Lupo")]
            .iter()
            .map(|(n, r)| parse_operator(&op_doc(n, r), &cfg).unwrap())
            .collect();
        let mut rng = Rng::new(3);
        for _ in 0..20 {
            let f = synthetic_operator(&ops[0], &ops, &mut rng);
            assert!(f.synthetic && f.name != "Amiya");
            assert!(!f.chunk.contains("Amiya"), "{}", f.chunk);
            assert!(f.chunk.contains(&format!("[Code Name] {}", f.name)));
            let race = &f.fields.iter().find(|(k, _)| k == "Race").unwrap().1;
            assert!(f.chunk.contains(&format!("[Race] {race}")));
            assert!(race == "Cautus/Chimera" || race == "Lupo");
        }
    }
}

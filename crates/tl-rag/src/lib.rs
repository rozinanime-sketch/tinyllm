//! tl-rag: ответы на вопросы по собранным текстам (retrieval-augmented generation).
//!
//! 1. `Index` режет документы из хранилища tl-data на фрагменты и строит обратный индекс.
//! 2. `Index::search` находит фрагменты, подходящие к вопросу.
//! 3. `build_prompt` собирает из них нумерованные источники для LLM.
//! 4. `Generator` (сейчас — OpenAI-совместимый сервер) пишет ответ со ссылками [1], [2]...

pub mod chunk;
pub mod gate;
pub mod graph;
pub mod index;
pub mod llm;
pub mod leaks;
pub mod lore_eval;
pub mod rerank;
pub mod names;
pub mod own;
pub mod qa;
pub mod text;
pub mod tools;
pub mod memory;
pub mod swarm;
pub mod translate;
pub mod mcp;

pub use chunk::{chunk_document, ChunkConfig};
pub use graph::{LoreGraph, Relation, CANONICAL_GRAPH};
pub use index::{reciprocal_rank_fusion, Hit, Index, SemanticIndex};
pub use llm::{Generator, OpenAiCompatible};
pub use memory::{DialogueMemory, DialogueTurn, MemorySnippet};
pub use names::Names;
pub use own::{ModelBackend, OwnModel};
pub use swarm::{NodePeer, SwarmManager};
pub use tools::{SystemTool, ToolResult};

/// Есть ли в тексте кириллица (язык отказа: русский вопрос — русский ответ).
pub fn is_cyrillic_text(s: &str) -> bool {
    s.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub const SYSTEM_PROMPT: &str = "\
You are a lore assistant for the game Arknights. Answer the question using only the numbered \
sources provided. Cite the sources you rely on like [1] or [2][3]. Sources marked (fan) are fan \
opinions or theories, not canon: say so when you use them. If the sources do not contain the \
answer, say that you do not know instead of guessing. Answer in the same language as the question.";

/// Сообщение пользователя для LLM: источники, затем вопрос. Источников берётся столько,
/// сколько влезает в `max_chars` (контекст маленьких локальных моделей ограничен).
pub fn build_prompt(question: &str, hits: &[Hit], max_chars: usize) -> (String, usize) {
    let mut sources = String::new();
    let mut used = 0;
    for (i, h) in hits.iter().enumerate() {
        let kind = if h.canon { "canon" } else { "fan" };
        let block = format!("[{}] ({kind}) {}\n\n", i + 1, h.text.trim());
        if used > 0 && sources.len() + block.len() > max_chars {
            break;
        }
        sources.push_str(&block);
        used += 1;
    }
    (format!("Sources:\n\n{sources}Question: {question}"), used)
}

/// Кто пишет ответ по найденным фрагментам: своя модель или внешняя LLM.
pub trait Answerer {
    fn name(&self) -> String;
    /// Промпт и источники, которые в него вошли (в порядке их номеров [1], [2], ...).
    fn prompt(&self, question: &str, query: &str, hits: &[Hit]) -> (String, Vec<Hit>);
    fn complete(&self, prompt: &str) -> Result<String>;
    /// Отказаться без генерации: в источниках `used` для запроса `query` ответа нет
    /// (см. [`gate`]). По умолчанию — никогда.
    fn refuses(&self, _query: &str, _used: &[Hit]) -> bool {
        false
    }

    /// Ответы на несколько промптов; по умолчанию — по одному.
    fn complete_many(&self, prompts: &[String]) -> Result<Vec<String>> {
        prompts.iter().map(|p| self.complete(p)).collect()
    }
}

/// Внешняя LLM с OpenAI-совместимым API: все найденные источники, системная инструкция.
pub struct ExternalLlm(pub OpenAiCompatible);

impl Answerer for ExternalLlm {
    fn name(&self) -> String {
        self.0.name()
    }

    fn prompt(&self, question: &str, _query: &str, hits: &[Hit]) -> (String, Vec<Hit>) {
        let (prompt, used) = build_prompt(question, hits, 12_000);
        (format!("{SYSTEM_PROMPT}\n\n{prompt}"), hits[..used].to_vec())
    }

    fn complete(&self, prompt: &str) -> Result<String> {
        // системная инструкция уже в начале промпта, отделяем её обратно
        let user = prompt.strip_prefix(SYSTEM_PROMPT).unwrap_or(prompt).trim_start();
        self.0.chat(SYSTEM_PROMPT, user, 700)
    }
}

/// Русские слова из вопросов -> английские слова, которыми то же самое написано в текстах игры.
/// Поиск и сжатие источников работают по английским словам; имена пока нужно писать латиницей.
const RU_GLOSSARY: &[(&[&str], &str)] = &[
    (&["чернобог", "чернобоге", "чернобога", "чернобогу", "chernobog"], "Chernobog Reunion Evil Time 0-1 Catastrophe"),
    (&["раса", "расы", "расе", "расу", "расой", "народ", "народа", "народу"], "race"),
    (&["рост", "ростом", "роста", "высок", "высока", "высокий", "высокая"], "height tall"),
    (&["рождения", "рождение"], "birth"),
    (&["родился", "родилась", "родина", "родины", "родом"], "born birth place"),
    (&["класс", "класса", "классу"], "class"),
    (&["пол", "мужчина", "женщина", "парень", "девушка"], "gender"),
    (&["опыт", "опыта", "боях", "боёв", "боев", "сражается"], "combat experience"),
    (&["говорит", "сказал", "сказала", "говорил", "говорила", "реплика", "реплику"], "says"),
    (&["происходит", "перескажи", "пересказ", "сюжет", "сюжете", "случилось"], "happens plot story"),
    (&["фракция", "фракции", "фракцию", "организация", "организации", "организацию", "состоит"], "faction"),
    (&["часть", "части", "частью", "глава", "главе", "главы", "эпизод", "эпизоде", "эпизода", "серия", "серии"], "part episode chapter"),
];

/// Дописывает к вопросу английские слова, которыми то же самое написано в текстах игры:
/// «Какая раса у Amiya?» -> «Какая раса у Amiya? race», «How tall is Texas?» -> «… height».
pub fn expand_query(question: &str) -> String {
    let mut extra: Vec<&str> = Vec::new();
    for w in question.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase) {
        for (forms, en) in RU_GLOSSARY {
            if forms.contains(&w.as_str()) && !extra.contains(en) {
                extra.push(en);
            }
        }
        // Распознавание номера главы / эпизода / части
        if w == "1" || w == "01" || w == "первой" || w == "первая" || w == "первом" || w == "первую" {
            if !extra.contains(&"01") { extra.push("01"); }
            if !extra.contains(&"Part 1") { extra.push("Part 1"); }
        } else if w == "2" || w == "02" || w == "второй" || w == "вторая" || w == "втором" || w == "вторую" {
            if !extra.contains(&"02") { extra.push("02"); }
            if !extra.contains(&"Part 2") { extra.push("Part 2"); }
        } else if w == "3" || w == "03" || w == "третьей" || w == "третья" || w == "третьем" || w == "третью" {
            if !extra.contains(&"03") { extra.push("03"); }
        } else if w == "0" || w == "пролог" || w == "прологе" || w == "пролога" {
            if !extra.contains(&"Prologue") { extra.push("Prologue"); }
            if !extra.contains(&"0-1") { extra.push("0-1"); }
        }
        // английские слова вопроса, которые в досье написаны иначе: «tall» -> [Height]
        for (word, en) in qa::EXPANSIONS {
            if *word == w {
                extra.extend(en.iter().filter(|e| !question.to_lowercase().contains(**e)).copied());
            }
        }
    }
    // «кто такой X»: описание лежит в разделе [Profile] досье
    if qa::asks_who_is(question) && !question.to_lowercase().contains("profile") {
        extra.push("profile");
    }
    extra.dedup();
    let base = if extra.is_empty() {
        question.to_string()
    } else {
        format!("{question} {}", extra.join(" "))
    };

    if let Some(multihop) = CANONICAL_GRAPH.expand_query_multihop(&base) {
        multihop
    } else {
        base
    }
}

/// Есть ли в тексте кириллица (тогда для поиска по английским текстам вопрос надо перевести).
pub fn needs_translation(text: &str) -> bool {
    text.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

/// Просит LLM перевести вопрос на английский — поиск идёт по английским текстам игры.
pub fn translate_query(llm: &dyn Generator, question: &str) -> Result<String> {
    llm.chat(
        "Translate the user's question about the game Arknights into English. Keep character and \
         place names in their official English spelling. Output only the translation.",
        question,
        200,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(text: &str, canon: bool) -> Hit {
        Hit { chunk_id: 0, title: String::new(), canon, text: text.into(), score: 1.0 }
    }

    #[test]
    fn prompt_numbers_sources_and_respects_budget() {
        let hits = [hit("Amiya leads Rhodes Island.", true), hit("Theory: X.", false), hit(&"z".repeat(500), true)];
        let (p, used) = build_prompt("Who is Amiya?", &hits, 120);
        assert_eq!(used, 2);
        assert!(p.contains("[1] (canon) Amiya leads Rhodes Island."));
        assert!(p.contains("[2] (fan) Theory: X."));
        assert!(!p.contains("[3]"));
        assert!(p.ends_with("Question: Who is Amiya?"));
        // первый источник берётся всегда, даже если он больше бюджета
        assert_eq!(build_prompt("q", &hits[2..], 10).1, 1);
    }

    #[test]
    fn glossary_adds_english_words() {
        assert_eq!(expand_query("Какая раса у Amiya?"), "Какая раса у Amiya? race");
        assert_eq!(expand_query("Какой рост и класс у Texas?"), "Какой рост и класс у Texas? height tall class");
        // «расскажи» не путается с «раса»: сравниваются целые слова
        assert_eq!(expand_query("Расскажи про Amiya"), "Расскажи про Amiya profile"); // «кто такой» — описание из [Profile]
        assert_eq!(expand_query("What is Amiya's race?"), "What is Amiya's race?");
        assert_eq!(expand_query("How tall is Hoshiguma?"), "How tall is Hoshiguma? height");
        assert_eq!(expand_query("Where was Saria born?"), "Where was Saria born? birth");

        // Multi-hop Graph Expansion
        let expanded = expand_query("Who is the leader of the squad Kroos belongs to?");
        assert!(expanded.contains("Fang"));
        assert!(expanded.contains("Reserve Op Team A1"));
    }

    #[test]
    fn detects_cyrillic() {
        assert!(needs_translation("Кто такая Кельтсия?"));
        assert!(!needs_translation("Who is Kal'tsit?"));
    }
}

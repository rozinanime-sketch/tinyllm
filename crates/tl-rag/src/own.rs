//! Своя модель как отвечающий. Промпт строится ровно так же, как в обучающих парах
//! (`tl-rag make-qa`): сжатые источники, нумерация, спецтокены.

use tl_model::Model;
use tl_tokenizer::Tokenizer;

use crate::index::Hit;
use crate::qa::{compress, format_prompt, QaConfig};
use crate::{Answerer, Result};

/// Сколько токенов контекста оставить под ответ с цитатой (как в `tl_train::sft::eval_qa`).
const ANSWER_RESERVE: usize = 96;

pub struct OwnModel {
    pub model: Model,
    pub tok: Tokenizer,
    /// Есть ли в источниках ответ — решает он, а не модель (если задан).
    pub gate: Option<crate::gate::AnswerGate>,
    pub n_sources: usize,
    pub source_words: usize,
    pub max_answer_tokens: usize,
}

impl OwnModel {
    /// Загружает модель и автоматически подбирает совместимый токенизатор по размеру словаря.
    pub fn load_auto(model_path: &str) -> Result<OwnModel> {
        let model = Model::load(model_path)?;
        let tok_path = if model.cfg.vocab_size == 8192 && std::path::Path::new("data/models/arknights-v3-8k.bpe").exists() {
            "data/models/arknights-v3-8k.bpe"
        } else if std::path::Path::new("data/models/arknights-ru-4k.bpe").exists() {
            "data/models/arknights-ru-4k.bpe"
        } else {
            "data/models/tokenizer.bpe"
        };
        let tok = Tokenizer::load(tok_path)?;
        if model.cfg.vocab_size != tok.vocab_size() {
            return Err(format!(
                "model {model_path} has vocab {} but tokenizer {tok_path} has {}",
                model.cfg.vocab_size,
                tok.vocab_size()
            )
            .into());
        }
        Ok(OwnModel::new(model, tok))
    }

    pub fn load(model_path: &str, tokenizer_path: &str) -> Result<OwnModel> {
        let model = Model::load(model_path)?;
        let tok = Tokenizer::load(tokenizer_path)?;
        if model.cfg.vocab_size != tok.vocab_size() {
            return Err(format!(
                "model {model_path} has vocab {} but tokenizer {tokenizer_path} has {}",
                model.cfg.vocab_size,
                tok.vocab_size()
            )
            .into());
        }
        Ok(OwnModel::new(model, tok))
    }

    /// Те же параметры источников, что у обучающих пар.
    pub fn new(model: Model, tok: Tokenizer) -> OwnModel {
        let qa = QaConfig::default();
        OwnModel { model, tok, gate: None, n_sources: qa.n_sources, source_words: qa.source_words, max_answer_tokens: 120 }
    }
}

/// Источники для своей модели: первые `n_sources` найденных фрагментов, сжатые под запрос;
/// если промпт не влезает в контекст `ctx` с запасом под ответ, источники отбрасываются с конца.
/// Тем же путём собираются обучающие пары из поиска (`tl-rag make-qa --retrieved`).
pub fn select_sources(
    tok: &Tokenizer,
    ctx: usize,
    n_sources: usize,
    source_words: usize,
    question: &str,
    query: &str,
    hits: &[Hit],
) -> (Vec<String>, Vec<Hit>) {
    let mut used: Vec<Hit> = hits.iter().take(n_sources).cloned().collect();
    let graph_fact = crate::graph::CANONICAL_GRAPH.synthesize_relation_paths(question);
    loop {
        let mut sources: Vec<String> = used.iter().map(|h| compress(query, &h.text, source_words)).collect();
        if let Some(fact) = &graph_fact {
            sources.insert(0, fact.clone());
        }
        let fits = tok.encode(&format_prompt(&sources, question)).len() + ANSWER_RESERVE <= ctx;
        if fits || used.len() <= 1 {
            return (sources, used);
        }
        used.pop();
    }
}

impl Answerer for OwnModel {
    fn name(&self) -> String {
        format!("own model ({} params, context {})", tl_nn::Module::num_params(&self.model), self.model.cfg.max_seq_len)
    }

    fn prompt(&self, question: &str, query: &str, hits: &[Hit]) -> (String, Vec<Hit>) {
        let (sources, used) = select_sources(&self.tok, self.model.cfg.max_seq_len, self.n_sources, self.source_words, question, query, hits);
        (format_prompt(&sources, question), used)
    }

    fn refuses(&self, query: &str, used: &[Hit]) -> bool {
        self.gate.as_ref().is_some_and(|g| g.refuses(query, used))
    }

    fn complete(&self, prompt: &str) -> Result<String> {
        Ok(tl_train::sft::answer(&self.model, &self.tok, prompt, self.max_answer_tokens))
    }

    /// На видеокарте — пачками (`tl_train::sft::answer_batch`), те же ответы, что по одному.
    fn complete_many(&self, prompts: &[String]) -> Result<Vec<String>> {
        let prompts: Vec<&str> = prompts.iter().map(String::as_str).collect();
        Ok(tl_train::sft::answer_batch(&self.model, &self.tok, &prompts, self.max_answer_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tl_model::Config;
    use tl_tensor::Rng;
    use tl_tokenizer::DEFAULT_SPECIALS;

    fn hit(title: &str, body: &str) -> Hit {
        Hit { chunk_id: 0, title: title.into(), canon: true, text: format!("{title}\n{body}"), score: 1.0 }
    }

    fn own(ctx: usize) -> OwnModel {
        let tok = Tokenizer::train("Operator file: Amiya [Race] Cautus", 256 + DEFAULT_SPECIALS.len() + 10, DEFAULT_SPECIALS, false);
        let cfg = Config { d_model: 16, n_layers: 1, n_heads: 2, d_ff: 32, max_seq_len: ctx, ..Config::debug(tok.vocab_size()) };
        OwnModel::new(Model::new(cfg, &mut Rng::new(0)), tok)
    }

    #[test]
    fn prompt_matches_training_format() {
        let hits = [hit("Operator file: Amiya", "[Race] Cautus\n[Height] 142cm"), hit("Operator file: Texas", "[Race] Vouivre")];
        let (prompt, used) = own(4096).prompt("What is Amiya's race?", "What is Amiya's race?", &hits);
        assert_eq!(used.len(), 2);
        assert!(prompt.starts_with("<|context|>\n[1] Operator file: Amiya\n"));
        assert!(prompt.contains("[2] Operator file: Texas\n[Race] Vouivre\n"));
        assert!(prompt.ends_with("<|user|>\nWhat is Amiya's race?\n<|assistant|>\n"));
    }

    #[test]
    fn sources_are_dropped_to_fit_the_context() {
        // источник ≈ 90 токенов: в контекст 220 с запасом 64 под ответ влезает один, но не два
        let long = "a ".repeat(40);
        let hits = [hit("A", &long), hit("B", &long), hit("C", &long)];
        let model = own(220);
        let (prompt, used) = model.prompt("q", "q", &hits);
        assert_eq!(used.len(), 1);
        assert_eq!(used[0].title, "A", "sources are dropped from the end");
        assert!(model.tok.encode(&prompt).len() + ANSWER_RESERVE <= 220);
        // ответ генерируется (модель случайная, важно лишь, что цепочка работает)
        assert!(model.complete(&prompt).is_ok());
    }

    #[test]
    fn graph_rag_prepends_relation_facts_into_sources() {
        let hits = [hit("Operator file: Fang", "[Role] Vanguard\nLeader of Reserve Op Team A1")];
        let model = own(4096);
        let q = "Who is the leader of the squad Kroos belongs to?";
        let (prompt, used) = model.prompt(q, q, &hits);

        assert_eq!(used.len(), 1);
        // [1] содержит связи графа
        assert!(prompt.contains("Kroos -> Отряд: Reserve Op Team A1 -> Командир: Fang"), "got: {prompt}");
        // [2] содержит текстовый фрагмент
        assert!(prompt.contains("[2] Operator file: Fang"), "got: {prompt}");
    }
}

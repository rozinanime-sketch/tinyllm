//! Своя модель как отвечающий. Промпт строится ровно так же, как в обучающих парах
//! (`tl-rag make-qa`): сжатые источники, нумерация, спецтокены.

use std::rc::Rc;
use tl_model::{BlockPool, Config, Model, PagedForwardModel, PagedKvCache, QuantizedModel};
use tl_tokenizer::Tokenizer;

use crate::index::Hit;
use crate::qa::{compress, format_prompt, QaConfig};
use crate::{Answerer, Result};

/// Сколько токенов контекста оставить под ответ с цитатой (как в `tl_train::sft::eval_qa`).
const ANSWER_RESERVE: usize = 96;

pub enum ModelBackend {
    Full(Model),
    Quant(QuantizedModel),
}

impl PagedForwardModel for ModelBackend {
    fn config(&self) -> &Config {
        match self {
            Self::Full(m) => &m.cfg,
            Self::Quant(m) => &m.cfg,
        }
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        match self {
            Self::Full(m) => m.forward_paged_step(tok, cache, pool),
            Self::Quant(m) => {
                let mut logits = vec![0.0f32; m.cfg.vocab_size];
                m.forward_paged_step(tok, cache, pool, &mut logits);
                logits
            }
        }
    }
}

pub struct OwnModel {
    pub backend: Rc<ModelBackend>,
    pub tok: Tokenizer,
    /// Есть ли в источниках ответ — решает он, а не модель (если задан).
    pub gate: Option<crate::gate::AnswerGate>,
    pub n_sources: usize,
    pub source_words: usize,
    pub max_answer_tokens: usize,
}

impl OwnModel {
    pub fn cfg(&self) -> &Config {
        match &*self.backend {
            ModelBackend::Full(m) => &m.cfg,
            ModelBackend::Quant(m) => &m.cfg,
        }
    }

    pub fn to_gpu(&self) -> Result<String> {
        match &*self.backend {
            ModelBackend::Full(m) => m.to_gpu().map_err(|e| e.into()),
            ModelBackend::Quant(_) => Err("GPU not supported for quantized model directly; using CPU AVX2".into()),
        }
    }

    pub fn to_hybrid_gpu(&self, n_gpu_layers: usize) -> Result<String> {
        match &*self.backend {
            ModelBackend::Full(m) => m.to_hybrid_gpu(n_gpu_layers).map_err(|e| e.into()),
            ModelBackend::Quant(_) => Err("GPU not supported for quantized model directly; using CPU AVX2".into()),
        }
    }

    /// Загружает модель и автоматически подбирает совместимый токенизатор по размеру словаря.
    pub fn load_auto(model_path: &str) -> Result<OwnModel> {
        let is_quant = model_path.contains("-q4")
            || model_path.contains("q4_0")
            || model_path.contains("-q3")
            || model_path.contains("q3_k")
            || model_path.contains("-mixed")
            || model_path.contains("quant");
        let (backend, vocab_size) = if is_quant {
            let qm = QuantizedModel::load(model_path).map_err(|e| format!("{model_path}: {e}"))?;
            let v = qm.cfg.vocab_size;
            (Rc::new(ModelBackend::Quant(qm)), v)
        } else {
            let m = Model::load(model_path).map_err(|e| format!("{model_path}: {e}"))?;
            let v = m.cfg.vocab_size;
            (Rc::new(ModelBackend::Full(m)), v)
        };

        let find_file = |rel: &str| -> Option<std::path::PathBuf> {
            let p = std::path::Path::new(rel);
            if p.exists() {
                return Some(p.to_path_buf());
            }
            let p2 = std::path::Path::new("../../").join(rel);
            if p2.exists() {
                return Some(p2);
            }
            let p3 = std::path::Path::new("../").join(rel);
            if p3.exists() {
                return Some(p3);
            }
            None
        };

        let tok_path_opt = if (model_path.contains("multilingual") || model_path.contains("1.5b") || model_path.contains("amiya-1.5b"))
            && find_file("data/models/arknights-multilingual-8k.bpe").is_some()
        {
            find_file("data/models/arknights-multilingual-8k.bpe")
        } else if vocab_size == 8192 && find_file("data/models/arknights-v3-8k.bpe").is_some() {
            find_file("data/models/arknights-v3-8k.bpe")
        } else if vocab_size == 8192 && find_file("data/models/arknights-multilingual-8k.bpe").is_some() {
            find_file("data/models/arknights-multilingual-8k.bpe")
        } else if let Some(p) = find_file("data/models/arknights-ru-4k.bpe") {
            Some(p)
        } else {
            find_file("data/models/tokenizer.bpe")
        };

        let tok = if let Some(tok_path) = tok_path_opt {
            let loaded = Tokenizer::load(&tok_path)?;
            if vocab_size != loaded.vocab_size() {
                return Err(format!(
                    "model {model_path} has vocab {vocab_size} but tokenizer {} has {}",
                    tok_path.display(),
                    loaded.vocab_size()
                )
                .into());
            }
            loaded
        } else {
            // CI / Headless fallback: создаем валидный совместимый BPE токенизатор заданного vocab_size
            let needed_merges = vocab_size.saturating_sub(257);
            let merges: Vec<(u32, u32)> = (0..needed_merges).map(|i| (0, (i as u32) % 256)).collect();
            Tokenizer::from_merges(merges, &["<|endoftext|>"])
        };
        let qa = QaConfig::default();
        Ok(OwnModel {
            backend,
            tok,
            gate: None,
            n_sources: qa.n_sources,
            source_words: qa.source_words,
            max_answer_tokens: 120,
        })
    }

    pub fn load(model_path: &str, tokenizer_path: &str) -> Result<OwnModel> {
        let is_quant = model_path.contains("-q4")
            || model_path.contains("q4_0")
            || model_path.contains("-q3")
            || model_path.contains("q3_k")
            || model_path.contains("-mixed")
            || model_path.contains("quant");
        let (backend, vocab_size) = if is_quant {
            let qm = QuantizedModel::load(model_path).map_err(|e| format!("{model_path}: {e}"))?;
            let v = qm.cfg.vocab_size;
            (Rc::new(ModelBackend::Quant(qm)), v)
        } else {
            let m = Model::load(model_path).map_err(|e| format!("{model_path}: {e}"))?;
            let v = m.cfg.vocab_size;
            (Rc::new(ModelBackend::Full(m)), v)
        };
        let tok = Tokenizer::load(tokenizer_path)?;
        if vocab_size != tok.vocab_size() {
            return Err(format!(
                "model {model_path} has vocab {vocab_size} but tokenizer {tokenizer_path} has {}",
                tok.vocab_size()
            )
            .into());
        }
        let qa = QaConfig::default();
        Ok(OwnModel {
            backend,
            tok,
            gate: None,
            n_sources: qa.n_sources,
            source_words: qa.source_words,
            max_answer_tokens: 120,
        })
    }

    /// Те же параметры источников, что у обучающих пар.
    pub fn new(model: Model, tok: Tokenizer) -> OwnModel {
        let qa = QaConfig::default();
        OwnModel {
            backend: Rc::new(ModelBackend::Full(model)),
            tok,
            gate: None,
            n_sources: qa.n_sources,
            source_words: qa.source_words,
            max_answer_tokens: 120,
        }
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
        format!("own model (context {})", self.cfg().max_seq_len)
    }

    fn prompt(&self, question: &str, query: &str, hits: &[Hit]) -> (String, Vec<Hit>) {
        let (sources, used) = select_sources(&self.tok, self.cfg().max_seq_len, self.n_sources, self.source_words, question, query, hits);
        (format_prompt(&sources, question), used)
    }

    fn refuses(&self, query: &str, used: &[Hit]) -> bool {
        self.gate.as_ref().is_some_and(|g| g.refuses(query, used))
    }

    fn complete(&self, prompt: &str) -> Result<String> {
        match &*self.backend {
            ModelBackend::Full(m) => Ok(tl_train::sft::answer(m, &self.tok, prompt, self.max_answer_tokens)),
            ModelBackend::Quant(qm) => {
                let eot = self.tok.special_id("<|endoftext|>").map(|i| i as usize);
                let ids: Vec<usize> = self.tok.encode(prompt).into_iter().map(|i| i as usize).collect();
                let mut session = tl_model::QuantizedSession::new(qm);
                session.feed(&ids);
                let (gen, _steps) = session.generate_with_lookup(self.max_answer_tokens, eot, 3, 5);
                let gen_u32: Vec<u32> = gen.into_iter().map(|i| i as u32).collect();
                Ok(self.tok.decode(&gen_u32).trim().to_string())
            }
        }
    }

    fn complete_many(&self, prompts: &[String]) -> Result<Vec<String>> {
        prompts.iter().map(|p| self.complete(p)).collect()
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
        let long = "a ".repeat(40);
        let hits = [hit("A", &long), hit("B", &long), hit("C", &long)];
        let model = own(220);
        let (prompt, used) = model.prompt("q", "q", &hits);
        assert_eq!(used.len(), 1);
        assert_eq!(used[0].title, "A", "sources are dropped from the end");
        assert!(model.tok.encode(&prompt).len() + ANSWER_RESERVE <= 220);
        assert!(model.complete(&prompt).is_ok());
    }

    #[test]
    fn graph_rag_prepends_relation_facts_into_sources() {
        let hits = [hit("Operator file: Fang", "[Role] Vanguard\nLeader of Reserve Op Team A1")];
        let model = own(4096);
        let q = "Who is the leader of the squad Kroos belongs to?";
        let (prompt, used) = model.prompt(q, q, &hits);

        assert_eq!(used.len(), 1);
        assert!(prompt.contains("Kroos -> Отряд: Reserve Op Team A1 -> Командир: Fang"), "got: {prompt}");
        assert!(prompt.contains("[2] Operator file: Fang"), "got: {prompt}");
    }
}

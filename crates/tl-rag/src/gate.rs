//! Есть ли в источниках ответ — решается отдельно от модели (как оценщик найденного
//! в CRAG, Yan и др., 2024). Модель, обученная то отказываться, то отвечать, качается:
//! мало отказов в данных — выдумывает, много — отказывается и там, где ответ есть
//! (medium-v7 и v8). Здесь это градиентный бустинг (tl-boost, Logistic) по признакам
//! источников, попавших в промпт: если ответа нет, система отказывается без модели.

use crate::index::{find_names, Hit};
use crate::rerank::{features, FEATURES};

/// Сколько источников промпта смотрит классификатор (у своей модели их 3).
pub const SLOTS: usize = 3;
/// Где лежит обученный классификатор по умолчанию.
pub const DEFAULT_PATH: &str = "data/models/gate.tlb";

/// Имена признаков: «s0 bm25», …, «s2 starts with the scene summary», «sources».
pub fn feature_names() -> Vec<String> {
    let mut names: Vec<String> = (0..SLOTS).flat_map(|s| FEATURES.iter().map(move |f| format!("s{s} {f}"))).collect();
    names.push("sources".into());
    names
}

/// Признаки вопроса `query` и источников `used` (по порядку промпта): признаки
/// ранжировщика каждого источника (недостающие — нули) и их число.
pub fn gate_features(query: &str, operator_names: &[String], used: &[Hit]) -> Vec<f32> {
    let names = find_names(query, operator_names);
    let best = used.iter().map(|h| h.score).fold(0.0, f32::max);
    let mut x = Vec::with_capacity(SLOTS * FEATURES.len() + 1);
    for slot in 0..SLOTS {
        match used.get(slot) {
            Some(h) => x.extend(features(query, &names, h, slot, best)),
            None => x.extend(std::iter::repeat_n(0.0, FEATURES.len())),
        }
    }
    x.push(used.len() as f32);
    x
}

pub struct AnswerGate {
    pub model: tl_boost::Model,
    /// Ниже этой вероятности «ответ есть» — отказ.
    pub threshold: f32,
    operator_names: Vec<String>,
}

impl AnswerGate {
    /// Порог по умолчанию. Классификатор уверен: на 180 вопросах при 0.5 → 0.05 честных
    /// отказов почти столько же (24 → 23 из 25), а лишних на вопросах с ответом 36 → 23.
    pub const THRESHOLD: f32 = 0.1;

    pub fn load(path: &str, operator_names: Vec<String>) -> crate::Result<AnswerGate> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let model = tl_boost::Model::load(&text)?;
        if model.feature_names != feature_names() {
            return Err(format!("{path}: gate was trained on other features, retrain it (tl-rag train-gate)").into());
        }
        let threshold = std::env::var("TL_GATE_THRESHOLD").ok().and_then(|s| s.parse().ok()).unwrap_or(Self::THRESHOLD);
        Ok(AnswerGate { model, threshold, operator_names })
    }

    /// Классификатор по умолчанию: из `TL_GATE` (`off` — без него), иначе [`DEFAULT_PATH`],
    /// если файл есть. Ошибка загрузки печатается, и система отвечает без него.
    pub fn load_default(operator_names: Vec<String>) -> Option<AnswerGate> {
        let path = std::env::var("TL_GATE").unwrap_or_else(|_| DEFAULT_PATH.to_string());
        if path == "off" || (path == DEFAULT_PATH && !std::path::Path::new(&path).exists()) {
            return None;
        }
        AnswerGate::load(&path, operator_names).map_err(|e| eprintln!("gate: {e}")).ok()
    }

    /// Вероятность, что ответ есть в источниках `used`.
    pub fn probability(&self, query: &str, used: &[Hit]) -> f32 {
        self.model.probability(&gate_features(query, &self.operator_names, used))
    }

    pub fn refuses(&self, query: &str, used: &[Hit]) -> bool {
        if used.is_empty() {
            return true;
        }
        // Защитный обход (High-confidence bypass): если в первом источнике есть точное совпадение
        // по имени и искомому полю с уверенной оценкой поиска, отказ классификатора является ошибочным.
        if let Some(top) = used.first() {
            let names = find_names(query, &self.operator_names);
            let has_name = !names.is_empty() && names.iter().any(|n| top.title.contains(n.as_str()) || top.text.contains(n.as_str()));
            let q_words = crate::rerank::words(query);
            let field = crate::rerank::asked_field(&q_words);
            let has_field = field > 0 && (field == 7 || top.text.contains(crate::rerank::FIELDS[field - 1].1));
            if has_name && has_field && top.score >= 10.0 {
                return false;
            }
        }
        self.probability(query, used) < self.threshold
    }
}

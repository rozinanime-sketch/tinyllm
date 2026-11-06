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

    /// Калиброванная вероятность наличия ответа с учётом совпадения сущностей и целевых полей.
    /// Снижает ложные отказы (False Refusal Rate) при сохранении устойчивости к галлюцинациям.
    pub fn calibrated_probability(&self, query: &str, used: &[Hit]) -> f32 {
        if used.is_empty() {
            return 0.0;
        }
        let raw_p = self.probability(query, used);
        let names = find_names(query, &self.operator_names);
        let name_in_any = !names.is_empty() && used.iter().any(|h| names.iter().any(|n| h.title.contains(n.as_str()) || h.text.contains(n.as_str())));
        let q_words = crate::rerank::words(query);
        let field = crate::rerank::asked_field(&q_words);
        let field_in_any = field > 0 && used.iter().any(|h| hit_has_field(h, field));

        let bonus = match (name_in_any, field_in_any) {
            (true, true) => 0.35,
            (true, false) => 0.15,
            (false, true) => 0.10,
            (false, false) => 0.0,
        };
        (raw_p + bonus).clamp(0.0, 1.0)
    }

    pub fn refuses(&self, query: &str, used: &[Hit]) -> bool {
        if used.is_empty() {
            return true;
        }
        let names = find_names(query, &self.operator_names);
        let q_words = crate::rerank::words(query);
        let field = crate::rerank::asked_field(&q_words);

        // Защитный обход (High-confidence bypass) по всем источникам батча:
        // если в любом из источников есть точное совпадение по имени персонажа и искомому атрибуту
        for hit in used {
            let has_name = !names.is_empty() && names.iter().any(|n| hit.title.contains(n.as_str()) || hit.text.contains(n.as_str()));
            let has_field = field > 0 && hit_has_field(hit, field);
            if has_name && has_field && hit.score >= 5.0 {
                return false;
            }
        }
        self.calibrated_probability(query, used) < self.threshold
    }
}

/// Проверяет наличие запрашиваемого поля в источнике (включая валидацию класса оператора).
fn hit_has_field(hit: &Hit, field: usize) -> bool {
    match field {
        0 => false,
        7 => crate::rerank::hit_has_class(hit),
        f => hit.text.contains(crate::rerank::FIELDS[f - 1].1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_answer_gate_bypass_and_calibration() {
        let operators = vec!["Amiya".to_string(), "Kal'tsit".to_string()];
        // Создаем фиктивную модель бустинга
        let f_names = feature_names().join("\t");
        let gains = vec!["0.0"; feature_names().len()].join(" ");
        let model_text = format!("tl-boost 1\nobjective logistic\nfeatures {f_names}\ngain {gains}\nbase 0\n");
        let b_model = tl_boost::Model::load(&model_text).unwrap();
        let gate = AnswerGate {
            model: b_model,
            threshold: 0.7,
            operator_names: operators,
        };

        // Пустой список источников всегда вызывает отказ
        assert!(gate.refuses("Who is Amiya?", &[]));

        let hit_match = Hit {
            chunk_id: 1,
            title: "Operator file: Amiya".to_string(),
            canon: true,
            text: "Amiya is the leader of Rhodes Island. [Race] Cautus.".to_string(),
            score: 8.5,
        };

        // Точное совпадение по имени и расе во 2-м слоте с уверенной оценкой должно обходить отказ (bypass)
        let hit_dummy = Hit {
            chunk_id: 2,
            title: "Random scene".to_string(),
            canon: true,
            text: "Snow falls on Ursus plains.".to_string(),
            score: 2.0,
        };

        let used = vec![hit_dummy, hit_match];
        assert!(!gate.refuses("Какая раса у Amiya?", &used));

        // Проверяем вопрос о классе (field == 7): если источник БЕЗ класса, отказ НЕ сбрасывается!
        let hit_no_class = Hit {
            chunk_id: 3,
            title: "Story of Amiya".to_string(),
            canon: true,
            text: "Amiya walking in the garden without mentioning any role or profession.".to_string(),
            score: 7.0,
        };
        assert!(gate.refuses("Какой класс у Amiya?", &[hit_no_class]));

        // Если источник содержит класс оператора в формате досье
        let hit_with_class = Hit {
            chunk_id: 4,
            title: "Operator file: Amiya (Caster, rhodes)".to_string(),
            canon: true,
            text: "[Basic Info]\n[Code Name] Amiya\n[Class] Caster".to_string(),
            score: 7.0,
        };
        assert!(!gate.refuses("Какой класс у Amiya?", &[hit_with_class]));
    }
}

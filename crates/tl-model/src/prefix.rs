//! Префиксное кэширование KV-кэша (Radix / Prefix Caching в стиле SGLang / vLLM).
//!
//! Позволяет избежать повторного прогона (prefill) одних и тех же повторяющихся
//! системных промптов, инструкций и фрагментов контекста RAG.
//! При поступлении нового запроса ищется наиболее длинный совпадающий префикс токенов,
//! для которого KV-кэш уже вычислен, и вычисления выполняются только для оставшегося суффикса.

use std::time::Instant;
use crate::KvCache;

#[derive(Clone, Debug)]
struct PrefixNode {
    model_id: u64,
    tokens: Vec<usize>,
    cache: KvCache,
    last_logits: Option<Vec<f32>>,
    last_accessed: Instant,
    hits: usize,
}

/// LRU-хранилище префиксов KV-кэша с контролем максимального объема токенов.
#[derive(Clone, Debug)]
pub struct PrefixKvCache {
    max_tokens: usize,
    entries: Vec<PrefixNode>,
}

impl PrefixKvCache {
    /// Создает новый префиксный кэш с лимитом на суммарное число кэшированных токенов.
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens: max_tokens.max(512),
            entries: Vec::new(),
        }
    }

    /// Ищет самый длинный закэшированный префикс для переданной последовательности токенов.
    /// Возвращает длину совпавшего префикса и соответствующий снимок KV-кэша.
    pub fn match_longest(&mut self, tokens: &[usize]) -> Option<(usize, KvCache)> {
        self.match_longest_for_model(0, tokens).map(|(len, kv, _)| (len, kv))
    }

    /// Ищет самый длинный закэшированный префикс для заданной модели и последовательности токенов.
    /// Возвращает `(длина_префикса, снимок_кэша, кэшированные_логиты)`.
    /// Если совпал весь закэшированный префикс целиком, возвращаются готовые логиты последнего токена.
    pub fn match_longest_for_model(
        &mut self,
        model_id: u64,
        tokens: &[usize],
    ) -> Option<(usize, KvCache, Option<Vec<f32>>)> {
        if tokens.is_empty() || self.entries.is_empty() {
            return None;
        }

        let mut best_idx = None;
        let mut best_match_len = 0;

        for (idx, entry) in self.entries.iter().enumerate() {
            if model_id != 0 && entry.model_id != 0 && entry.model_id != model_id {
                continue;
            }

            let common_len = entry
                .tokens
                .iter()
                .zip(tokens.iter())
                .take_while(|(&a, &b)| a == b)
                .count();

            if common_len > best_match_len {
                best_match_len = common_len;
                best_idx = Some(idx);
            }
        }

        if let (Some(idx), match_len) = (best_idx, best_match_len) {
            if match_len > 0 {
                let entry = &mut self.entries[idx];
                entry.last_accessed = Instant::now();
                entry.hits += 1;

                let mut kv = entry.cache.clone();
                let copy_dim = entry.cache.layers.first().map_or(0, |l| l.head_dim);
                let logits = if match_len == entry.tokens.len() {
                    entry.last_logits.clone()
                } else {
                    None
                };

                if match_len < entry.tokens.len() {
                    // Откатываем кэш до длины общего префикса с корректной размерностью CopyHead
                    kv.truncate(match_len, copy_dim);
                }
                return Some((match_len, kv, logits));
            }
        }

        None
    }

    /// Сохраняет последовательность токенов и её KV-кэш в префиксный кэш.
    pub fn insert(&mut self, tokens: &[usize], cache: &KvCache) {
        self.insert_for_model(0, tokens, cache, None);
    }

    /// Сохраняет последовательность токенов, её KV-кэш и логиты для конкретной модели.
    pub fn insert_for_model(
        &mut self,
        model_id: u64,
        tokens: &[usize],
        cache: &KvCache,
        last_logits: Option<&[f32]>,
    ) {
        if tokens.is_empty() {
            return;
        }

        // Проверяем, нет ли уже идентичной записи для этой модели
        if let Some(entry) = self.entries.iter_mut().find(|e| {
            (model_id == 0 || e.model_id == 0 || e.model_id == model_id) && e.tokens.as_slice() == tokens
        }) {
            entry.model_id = model_id;
            entry.cache = cache.clone();
            entry.last_logits = last_logits.map(|l| l.to_vec());
            entry.last_accessed = Instant::now();
            entry.hits += 1;
            return;
        }

        // Контроль бюджета памяти
        let needed_tokens = tokens.len();
        self.evict_if_needed(needed_tokens);

        self.entries.push(PrefixNode {
            model_id,
            tokens: tokens.to_vec(),
            cache: cache.clone(),
            last_logits: last_logits.map(|l| l.to_vec()),
            last_accessed: Instant::now(),
            hits: 1,
        });
    }

    /// Количество закэшированных префиксов.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Суммарное количество токенов во всех кэшированных префиксах.
    pub fn total_tokens(&self) -> usize {
        self.entries.iter().map(|e| e.tokens.len()).sum()
    }

    /// Очищает кэш.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn evict_if_needed(&mut self, incoming_tokens: usize) {
        while self.total_tokens() + incoming_tokens > self.max_tokens && !self.entries.is_empty() {
            // Вытесняем запись с самым давним доступом (LRU)
            let oldest_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_accessed)
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            self.entries.swap_remove(oldest_idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    #[test]
    fn test_prefix_matching_and_truncation() {
        let mut cfg = Config::debug(1000);
        cfg.d_model = 64;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 4;
        cfg.n_layers = 2;

        let mut p_cache = PrefixKvCache::new(4096);
        let mut kv = KvCache::new(&cfg);

        // Имитируем кэш из 10 токенов
        let dummy_k = vec![1.0f32; 4 * 16];
        let dummy_v = vec![2.0f32; 4 * 16];
        for _ in 0..10 {
            for l in &mut kv.layers {
                l.append(&dummy_k, &dummy_v, 1);
            }
        }
        assert_eq!(kv.len(), 10);

        let prompt_tokens = vec![101, 102, 103, 104, 105, 106, 107, 108, 109, 110];
        p_cache.insert(&prompt_tokens, &kv);
        assert_eq!(p_cache.len(), 1);

        // Новый запрос с совпадающим префиксом из 5 токенов
        let query_tokens = vec![101, 102, 103, 104, 105, 999, 888];
        let (matched_len, matched_kv) = p_cache.match_longest(&query_tokens).expect("should match");
        assert_eq!(matched_len, 5);
        assert_eq!(matched_kv.len(), 5);

        // Запрос без совпадения
        let mismatch = vec![555, 666, 777];
        assert!(p_cache.match_longest(&mismatch).is_none());
    }

    #[test]
    fn test_prefix_lru_eviction() {
        let mut cfg = Config::debug(1000);
        cfg.d_model = 32;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 2;
        cfg.n_layers = 1;

        // Лимит всего 600 токенов (минимум 512)
        let mut p_cache = PrefixKvCache::new(600);
        let kv = KvCache::new(&cfg);

        let t1 = vec![1; 300];
        p_cache.insert(&t1, &kv);
        assert_eq!(p_cache.total_tokens(), 300);

        let t2 = vec![2; 300];
        p_cache.insert(&t2, &kv);
        assert_eq!(p_cache.total_tokens(), 600);

        // Вставка третьей записи должна вытеснить первую (LRU)
        let t3 = vec![3; 200];
        p_cache.insert(&t3, &kv);
        assert!(p_cache.total_tokens() <= 600);
        assert_eq!(p_cache.len(), 2);
    }
}

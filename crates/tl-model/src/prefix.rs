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
            max_tokens: max_tokens.max(1),
            entries: Vec::new(),
        }
    }

    /// Максимальный бюджет токенов в кэше.
    #[inline]
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Ищет самый длинный закэшированный префикс для переданной последовательности токенов (устаревший одномодельный API).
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
            // Строгая изоляция: запись подходит только если model_id совпадает в точности.
            // Старые записи с model_id = 0 не подмешиваются к конкретным моделям (model_id != 0).
            if entry.model_id != model_id {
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

    /// Сохраняет последовательность токенов и её KV-кэш в префиксный кэш (устаревший одномодельный API).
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
        // Если последовательность пуста или превышает весь бюджет кэша, отклоняем вставку.
        // Это предотвращает бессмысленное вытеснение всех существующих записей и гарантирует лимит max_tokens.
        if tokens.is_empty() || tokens.len() > self.max_tokens {
            return;
        }

        // Проверяем, нет ли уже идентичной записи строго для этой модели
        if let Some(entry) = self.entries.iter_mut().find(|e| {
            e.model_id == model_id && e.tokens.as_slice() == tokens
        }) {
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

    #[test]
    fn test_prefix_cache_isolates_legacy_and_model_specific_entries() {
        let cfg = Config::debug(100);
        let mut p_cache = PrefixKvCache::new(1000);
        let kv = KvCache::new(&cfg);

        let t_legacy = vec![1, 2, 3, 4];
        let t_model_a = vec![1, 2, 3, 5];

        // 1. Вставляем legacy запись (model_id = 0)
        p_cache.insert(&t_legacy, &kv);

        // match_longest_for_model с ненулевым model_id НЕ должен матчить запись с model_id = 0
        assert!(p_cache.match_longest_for_model(100, &t_legacy).is_none());
        assert!(p_cache.match_longest(&t_legacy).is_some());

        // 2. Вставляем запись для модели 100
        p_cache.insert_for_model(100, &t_model_a, &kv, None);

        // Legacy match_longest (model_id = 0) НЕ должен матчить запись модели 100
        let (matched_len, _) = p_cache.match_longest(&t_model_a).expect("matches common prefix with legacy");
        assert_eq!(matched_len, 3); // совпали только [1, 2, 3] из legacy, но не 5!

        // Модель 200 не должна матчить запись модели 100
        assert!(p_cache.match_longest_for_model(200, &t_model_a).is_none());

        // Модель 100 успешно матчит свою запись
        let (m_len, _, _) = p_cache.match_longest_for_model(100, &t_model_a).expect("matches model 100");
        assert_eq!(m_len, 4);

        // 3. Вставляем запись для модели 200
        let t_model_c = vec![9, 8, 7, 6];
        p_cache.insert_for_model(200, &t_model_c, &kv, None);
        // Модель 100 не должна матчить запись модели 200
        assert!(p_cache.match_longest_for_model(100, &t_model_c).is_none());
        // Зато модель 200 находит полный префикс
        let (m_len_c, _, _) = p_cache.match_longest_for_model(200, &t_model_c).expect("matches model 200");
        assert_eq!(m_len_c, 4);
    }

    #[test]
    fn test_prefix_cache_rejects_oversized_entries_and_preserves_memory_bound() {
        let cfg = Config::debug(100);
        let mut p_cache = PrefixKvCache::new(100);
        let kv = KvCache::new(&cfg);

        // Заполняем кэш валидной записью на 40 токенов
        let valid_tokens = vec![1usize; 40];
        p_cache.insert(&valid_tokens, &kv);
        assert_eq!(p_cache.len(), 1);
        assert_eq!(p_cache.total_tokens(), 40);

        // Пытаемся вставить запись на 120 токенов (> max_tokens = 100)
        let oversized = vec![2usize; 120];
        p_cache.insert(&oversized, &kv);

        // Запись должна быть отклонена без вытеснения существующей
        assert_eq!(p_cache.len(), 1, "Oversized entry must not be inserted");
        assert_eq!(p_cache.total_tokens(), 40, "Existing entries must not be evicted for oversized request");

        // То же самое для insert_for_model
        p_cache.insert_for_model(42, &oversized, &kv, None);
        assert_eq!(p_cache.len(), 1);
        assert_eq!(p_cache.total_tokens(), 40);
        assert!(p_cache.total_tokens() <= p_cache.max_tokens());
    }

    #[test]
    fn test_prefix_cache_lifecycle_logits_hits_and_boundary_conditions() {
        let cfg = Config::debug(100);
        let mut p_cache = PrefixKvCache::new(50);
        let kv = KvCache::new(&cfg);

        // 1. is_empty() на пустом кэше
        assert!(p_cache.is_empty());
        assert_eq!(p_cache.len(), 0);

        // 2. Пустые токены при непустом кэше дают None
        let t1 = vec![10, 20, 30];
        let logits1 = vec![0.1f32, 0.2];
        p_cache.insert_for_model(1, &t1, &kv, Some(&logits1));
        assert!(!p_cache.is_empty());
        assert!(p_cache.match_longest_for_model(1, &[]).is_none());

        // 3. Полное совпадение возвращает logits
        let (len_full, _, logits_full) = p_cache.match_longest_for_model(1, &t1).expect("full match");
        assert_eq!(len_full, 3);
        assert_eq!(logits_full, Some(logits1.clone()));

        // 4. Частичное совпадение (префикс 2 из 3) не возвращает logits
        let query_partial = vec![10, 20, 999];
        let (len_part, _, logits_part) = p_cache.match_longest_for_model(1, &query_partial).expect("partial match");
        assert_eq!(len_part, 2);
        assert_eq!(logits_part, None);

        // 5. Граничное условие лимита: ровно max_tokens (50) разрешено
        p_cache.clear();
        assert!(p_cache.is_empty());
        let exact_budget = vec![7; 50];
        p_cache.insert_for_model(2, &exact_budget, &kv, None);
        assert_eq!(p_cache.total_tokens(), 50);
        assert_eq!(p_cache.len(), 1);

        // Ровно max_tokens + 1 (51) отклоняется
        let over_budget = vec![8; 51];
        p_cache.insert_for_model(3, &over_budget, &kv, None);
        assert_eq!(p_cache.total_tokens(), 50);
        assert_eq!(p_cache.len(), 1);

        // 6. Повторная вставка обновляет запись и увеличивает hits
        p_cache.insert_for_model(2, &exact_budget, &kv, Some(&[1.0]));
        assert_eq!(p_cache.len(), 1);
        assert_eq!(p_cache.total_tokens(), 50);
    }
}

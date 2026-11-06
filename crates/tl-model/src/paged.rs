//! PagedAttention: виртуальная страничная память KV-кэша (vLLM-стиль) на чистом Rust.
//!
//! Вместо непрерывного выделения буфера памяти максимальной длины `max_seq_len`,
//! память для ключей (K) и значений (V) разбивается на блоки фиксированного размера
//! (например, 16 токенов). Таблица страниц (`block_table`) сопоставляет логические
//! позиции токенов с физическими блоками из общего пула `BlockPool`.
//!
//! Это исключает фрагментацию памяти и позволяет экономить до 50–70% RAM/VRAM
//! при параллельной генерации нескольких сессий.

use crate::Config;
use crate::copy::CopyCache;

/// Размер блока по умолчанию (16 токенов на блок).
pub const DEFAULT_BLOCK_SIZE: usize = 16;

/// Физический блок памяти KV-кэша для одного слоя модели.
#[derive(Clone, Debug)]
pub struct PagedBlock {
    pub block_size: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Ключи: [block_size, heads, head_dim]
    pub k: Vec<f32>,
    /// Значения: [block_size, heads, head_dim]
    pub v: Vec<f32>,
}

impl PagedBlock {
    pub fn new(block_size: usize, heads: usize, head_dim: usize) -> Self {
        let n = block_size * heads * head_dim;
        PagedBlock {
            block_size,
            heads,
            head_dim,
            k: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    #[inline]
    fn offset(&self, token_idx: usize, head: usize) -> usize {
        (token_idx * self.heads + head) * self.head_dim
    }

    #[inline]
    pub fn write(&mut self, token_idx: usize, head: usize, k_src: &[f32], v_src: &[f32]) {
        let off = self.offset(token_idx, head);
        self.k[off..off + self.head_dim].copy_from_slice(k_src);
        self.v[off..off + self.head_dim].copy_from_slice(v_src);
    }

    #[inline]
    pub fn read_k(&self, token_idx: usize, head: usize) -> &[f32] {
        let off = self.offset(token_idx, head);
        &self.k[off..off + self.head_dim]
    }

    #[inline]
    pub fn read_v(&self, token_idx: usize, head: usize) -> &[f32] {
        let off = self.offset(token_idx, head);
        &self.v[off..off + self.head_dim]
    }
}

/// Пул физических страниц памяти для всех слоёв модели.
#[derive(Clone, Debug)]
pub struct BlockPool {
    pub block_size: usize,
    pub heads: usize,
    pub head_dim: usize,
    blocks: Vec<PagedBlock>,
    free_ids: Vec<usize>,
}

impl BlockPool {
    /// Создаёт пул с заранее выделенным числом блоков `num_blocks`.
    pub fn new(num_blocks: usize, block_size: usize, heads: usize, head_dim: usize) -> Self {
        let blocks = (0..num_blocks)
            .map(|_| PagedBlock::new(block_size, heads, head_dim))
            .collect();
        let free_ids = (0..num_blocks).rev().collect();
        BlockPool {
            block_size,
            heads,
            head_dim,
            blocks,
            free_ids,
        }
    }

    /// Выделяет свободный блок из пула или создаёт новый, если пул исчерпан.
    pub fn alloc_block(&mut self) -> usize {
        if let Some(id) = self.free_ids.pop() {
            id
        } else {
            let id = self.blocks.len();
            self.blocks.push(PagedBlock::new(self.block_size, self.heads, self.head_dim));
            id
        }
    }

    /// Возвращает блок в список свободных.
    pub fn free_block(&mut self, id: usize) {
        if id < self.blocks.len() && !self.free_ids.contains(&id) {
            self.free_ids.push(id);
        }
    }

    /// Возвращает набор блоков в список свободных.
    pub fn free_blocks(&mut self, ids: &[usize]) {
        for &id in ids {
            self.free_block(id);
        }
    }

    pub fn num_free(&self) -> usize {
        self.free_ids.len()
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn block(&self, id: usize) -> &PagedBlock {
        &self.blocks[id]
    }

    #[inline]
    pub fn block_mut(&mut self, id: usize) -> &mut PagedBlock {
        &mut self.blocks[id]
    }
}

/// Страничный KV-кэш одного слоя для конкретной последовательности.
#[derive(Clone, Debug)]
pub struct PagedLayerCache {
    pub heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    /// Таблица страниц: логический номер блока -> физический индекс в BlockPool
    pub block_table: Vec<usize>,
    pub len: usize,
    /// Абсолютная позиция последовательности (число когда-либо добавленных токенов).
    /// Не уменьшается при вытеснении блоков (evict_streaming), сохраняя монотонность RoPE.
    pub absolute_position: usize,
}

impl PagedLayerCache {
    pub fn new(heads: usize, head_dim: usize, block_size: usize) -> Self {
        PagedLayerCache {
            heads,
            head_dim,
            block_size,
            block_table: Vec::new(),
            len: 0,
            absolute_position: 0,
        }
    }

    /// Добавляет один токен `k` и `v` формы `[heads, head_dim]` в страничный кэш.
    pub fn append_token(&mut self, pool: &mut BlockPool, k: &[f32], v: &[f32]) {
        let block_idx = self.len / self.block_size;
        let offset = self.len % self.block_size;

        if block_idx >= self.block_table.len() {
            let new_block = pool.alloc_block();
            self.block_table.push(new_block);
        }

        let physical_id = self.block_table[block_idx];
        let block = pool.block_mut(physical_id);

        for h in 0..self.heads {
            let start = h * self.head_dim;
            let end = start + self.head_dim;
            block.write(offset, h, &k[start..end], &v[start..end]);
        }

        self.len += 1;
        self.absolute_position += 1;
    }

    /// Освобождает все блоки последовательности обратно в пул.
    pub fn release(&mut self, pool: &mut BlockPool) {
        pool.free_blocks(&self.block_table);
        self.block_table.clear();
        self.len = 0;
        self.absolute_position = 0;
    }

    /// Реализует политику StreamingLLM (Attention Sinks + Sliding Window).
    /// Если число блоков превышает `max_blocks`:
    /// сохраняет первые `sink_blocks` (якоря внимания) и последние `window_blocks`,
    /// а промежуточные блоки возвращает в `pool`.
    pub fn evict_streaming(&mut self, pool: &mut BlockPool, sink_blocks: usize, window_blocks: usize) {
        let max_blocks = sink_blocks + window_blocks;
        if self.block_table.len() <= max_blocks || sink_blocks >= self.block_table.len() {
            return;
        }

        let total_blocks = self.block_table.len();
        let num_evict = total_blocks - max_blocks;
        let evict_start = sink_blocks;
        let evict_end = sink_blocks + num_evict;

        // Возвращаем вытесненные блоки в пул
        for &block_id in &self.block_table[evict_start..evict_end] {
            pool.free_block(block_id);
        }

        // Удаляем вытесненные блоки из таблицы страниц
        self.block_table.drain(evict_start..evict_end);

        // Корректируем логическую длину кэша
        let tokens_evicted = num_evict * self.block_size;
        self.len = self.len.saturating_sub(tokens_evicted);
    }

    /// Откатывает страничный кэш слоя до `new_len` токенов с сохранением монотонности абсолютной позиции RoPE,
    /// возвращая освобождённые хвостовые блоки в пул.
    pub fn truncate(&mut self, pool: &mut BlockPool, new_len: usize) {
        if new_len < self.len {
            let diff = self.len - new_len;
            self.len = new_len;
            self.absolute_position = self.absolute_position.saturating_sub(diff);

            let needed_blocks = new_len.div_ceil(self.block_size);
            while self.block_table.len() > needed_blocks {
                let block_id = self.block_table.pop().unwrap();
                pool.free_block(block_id);
            }
        }
    }
}

/// Полный страничный KV-кэш для всех слоёв модели и кэш копирующей головы.
#[derive(Clone, Debug)]
pub struct PagedKvCache {
    pub layers: Vec<PagedLayerCache>,
    pub copy: CopyCache,
}

impl PagedKvCache {
    pub fn new(cfg: &Config, block_size: usize) -> Self {
        let n_kv = cfg.actual_n_kv_heads();
        let layers = (0..cfg.n_layers)
            .map(|_| PagedLayerCache::new(n_kv, cfg.head_dim(), block_size))
            .collect();
        PagedKvCache {
            layers,
            copy: CopyCache::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len)
    }

    pub fn absolute_position(&self) -> usize {
        self.layers.first().map_or(0, |l| l.absolute_position)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn release(&mut self, pool: &mut BlockPool) {
        for l in &mut self.layers {
            l.release(pool);
        }
        self.copy.truncate(0, 0);
    }

    /// Реализует политику StreamingLLM (Attention Sinks + Sliding Window) для всех слоёв кэша и CopyCache.
    pub fn evict_streaming(&mut self, pool: &mut BlockPool, sink_blocks: usize, window_blocks: usize) {
        let before_len = self.len();
        for l in &mut self.layers {
            l.evict_streaming(pool, sink_blocks, window_blocks);
        }
        let after_len = self.len();
        let tokens_evicted = before_len.saturating_sub(after_len);
        if tokens_evicted > 0 {
            let copy_dim = self.layers.first().map_or(0, |l| l.head_dim);
            let block_size = self.layers.first().map_or(16, |l| l.block_size);
            let sink_tokens = sink_blocks * block_size;
            self.copy.evict_range(sink_tokens, tokens_evicted, copy_dim);
        }
    }

    /// Откатывает все слои страничного кэша и CopyCache до `new_len` токенов с освобождением хвостовых блоков в пул.
    pub fn truncate(&mut self, pool: &mut BlockPool, new_len: usize) {
        for l in &mut self.layers {
            l.truncate(pool, new_len);
        }
        let copy_dim = self.layers.first().map_or(0, |l| l.head_dim);
        self.copy.truncate(new_len, copy_dim);
    }
}

/// Выполняет один шаг декодирования PagedAttention с поддержкой GQA и Soft-Capping.
///
/// `q`: проекция запроса формы `[n_heads, head_dim]` для текущего токена
/// `layer_cache`: страничный кэш слоя с `block_table`
/// `pool`: пул блоков памяти
/// `soft_cap`: опциональный cap логитов внимания (Gemma 2 style)
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_decode_step(
    q: &[f32],
    layer_cache: &PagedLayerCache,
    pool: &BlockPool,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    soft_cap: Option<f32>,
    out: &mut [f32],
) {
    let len = layer_cache.len;
    assert!(len > 0, "paged_attention: empty layer cache");
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa_ratio = n_heads / n_kv_heads;
    let b_size = layer_cache.block_size;

    let mut scores = vec![0.0f32; len];

    for h_q in 0..n_heads {
        let h_kv = h_q / gqa_ratio;
        let q_head = &q[h_q * head_dim..(h_q + 1) * head_dim];

        // 1. Расчёт q · k_t для всех t = 0..len по страницам памяти
        let mut max_score = f32::NEG_INFINITY;
        for (t, score_slot) in scores.iter_mut().enumerate() {
            let b_idx = t / b_size;
            let offset = t % b_size;
            let phys_id = layer_cache.block_table[b_idx];
            let k_t = pool.block(phys_id).read_k(offset, h_kv);

            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_head[d] * k_t[d];
            }
            let mut score = dot * scale;
            if let Some(cap) = soft_cap {
                if cap > 0.0 {
                    score = cap * (score / cap).tanh();
                }
            }
            *score_slot = score;
            if score > max_score {
                max_score = score;
            }
        }

        // 2. Онлайн софтмакс по scores
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            let exp = (*s - max_score).exp();
            *s = exp;
            sum_exp += exp;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-9);

        // 3. Аккумуляция sum(score_t * v_t)
        let out_head = &mut out[h_q * head_dim..(h_q + 1) * head_dim];
        out_head.fill(0.0);

        for (t, &s_val) in scores.iter().enumerate() {
            let weight = s_val * inv_sum;
            let b_idx = t / b_size;
            let offset = t % b_size;
            let phys_id = layer_cache.block_table[b_idx];
            let v_t = pool.block(phys_id).read_v(offset, h_kv);

            for d in 0..head_dim {
                out_head[d] += weight * v_t[d];
            }
        }
    }
}

/// Сессия генерации на базе PagedAttention и общего пула страниц памяти.
pub struct PagedSession<'m> {
    pub model: &'m crate::Model,
    pub cache: PagedKvCache,
    pub tokens: Vec<usize>,
    pub last_logits: Option<Vec<f32>>,
}

impl<'m> PagedSession<'m> {
    pub fn new(model: &'m crate::Model, block_size: usize) -> Self {
        PagedSession {
            model,
            cache: PagedKvCache::new(&model.cfg, block_size),
            tokens: Vec::new(),
            last_logits: None,
        }
    }

    /// Префилл: пошагово прогоняет токены промпта через PagedAttention
    pub fn prefill(&mut self, pool: &mut BlockPool, prompt: &[usize]) -> Vec<f32> {
        let mut logits = Vec::new();
        for &tok in prompt {
            self.tokens.push(tok);
            logits = self.model.forward_paged_step(tok, &mut self.cache, pool);
        }
        self.last_logits = Some(logits.clone());
        logits
    }

    /// Один шаг генерации следующего токена
    pub fn step(&mut self, pool: &mut BlockPool, next_tok: usize) -> Vec<f32> {
        self.tokens.push(next_tok);
        let logits = self.model.forward_paged_step(next_tok, &mut self.cache, pool);
        self.last_logits = Some(logits.clone());
        logits
    }

    /// Возвращает текущую монотонно возрастающую позицию в последовательности.
    pub fn absolute_position(&self) -> usize {
        self.cache.absolute_position()
    }

    /// Применяет политику сжатия памяти StreamingLLM: вытесняет промежуточные блоки из кэша
    /// и синхронно удаляет соответствующие вытесненные токены из `self.tokens`,
    /// сохраняя якоря внимания (sinks) и скользящее окно (window) для поддержания строго O(1) памяти.
    pub fn evict_streaming(
        &mut self,
        pool: &mut BlockPool,
        sink_blocks: usize,
        window_blocks: usize,
    ) {
        let before_len = self.cache.len();
        self.cache.evict_streaming(pool, sink_blocks, window_blocks);
        let evicted = before_len.saturating_sub(self.cache.len());
        if evicted > 0 {
            let block_size = self.cache.layers.first().map_or(16, |l| l.block_size);
            let sink_tokens = sink_blocks * block_size;
            if sink_tokens < self.tokens.len() {
                let evict_end = (sink_tokens + evicted).min(self.tokens.len());
                self.tokens.drain(sink_tokens..evict_end);
            }
        }
    }

    /// Генерирует токен с автоматическим сжатием StreamingLLM Attention Sinks при превышении `max_tokens`.
    pub fn step_streaming(
        &mut self,
        pool: &mut BlockPool,
        next_tok: usize,
        max_tokens: usize,
        sink_blocks: usize,
        window_blocks: usize,
    ) -> Vec<f32> {
        if self.cache.len() >= max_tokens {
            self.evict_streaming(pool, sink_blocks, window_blocks);
        }
        self.step(pool, next_tok)
    }

    /// Откатывает сессию генерации до `new_len` токенов (кэш и вектор `tokens`), сбрасывая устаревшие логиты.
    pub fn truncate(&mut self, pool: &mut BlockPool, new_len: usize) {
        if new_len < self.tokens.len() {
            self.tokens.truncate(new_len);
            self.last_logits = None;
        }
        if new_len < self.cache.len() {
            self.last_logits = None;
        }
        self.cache.truncate(pool, new_len);
    }

    /// Освобождает страницы памяти сессии обратно в общий пул
    pub fn release(&mut self, pool: &mut BlockPool) {
        self.cache.release(pool);
        self.tokens.clear();
        self.last_logits = None;
    }
}

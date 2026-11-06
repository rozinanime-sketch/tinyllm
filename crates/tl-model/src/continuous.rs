//! Continuous Batching Engine: динамическое управление запросами и параллельный инференс
//! с виртуальной страничной памятью KV-кэша ([`PagedKvCache`] и [`BlockPool`]).
//!
//! # Архитектура и принципы:
//! 1. **Динамический прием запросов**: Новые запросы поступают в очередь и начинают
//!    обрабатываться на ближайшей итерации без ожидания завершения текущего батча.
//! 2. **Немедленное освобождение памяти**: При получении стоп-токена или исчерпании `max_new_tokens`
//!    страницы памяти последовательности немедленно возвращаются в общий [`BlockPool`].
//! 3. **Разнородный батч без выравнивания (No Padding)**: Запросы с разной длиной промпта и
//!    разной скоростью вывода обслуживаются совместно без лишних вычислений.
//! 4. **Chunked Prefill**: Обработка длинных промптов разбивается на порции (чанги),
//!    предотвращая «замирание» (latency spike) для уже генерирующих последовательностей.

use std::collections::VecDeque;

use crate::{greedy_no_repeat, BlockPool, Config, Model, PagedKvCache, QuantizedModel, DEFAULT_BLOCK_SIZE};

/// Общий типаж для моделей, поддерживающих пошаговый инференс со страничным KV-кэшем.
pub trait PagedForwardModel {
    fn config(&self) -> &Config;
    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32>;
}

impl PagedForwardModel for Model {
    fn config(&self) -> &Config {
        &self.cfg
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        self.forward_paged_step(tok, cache, pool)
    }
}

impl PagedForwardModel for QuantizedModel {
    fn config(&self) -> &Config {
        &self.cfg
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.forward_paged_step(tok, cache, pool, &mut logits);
        logits
    }
}

impl<M: PagedForwardModel + ?Sized> PagedForwardModel for &M {
    fn config(&self) -> &Config {
        (**self).config()
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        (**self).forward_paged_step(tok, cache, pool)
    }
}

impl<M: PagedForwardModel + ?Sized> PagedForwardModel for Box<M> {
    fn config(&self) -> &Config {
        (**self).config()
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        (**self).forward_paged_step(tok, cache, pool)
    }
}

impl<M: PagedForwardModel + ?Sized> PagedForwardModel for std::rc::Rc<M> {
    fn config(&self) -> &Config {
        (**self).config()
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        (**self).forward_paged_step(tok, cache, pool)
    }
}

impl<M: PagedForwardModel + ?Sized> PagedForwardModel for std::sync::Arc<M> {
    fn config(&self) -> &Config {
        (**self).config()
    }

    fn forward_paged_step(&self, tok: usize, cache: &mut PagedKvCache, pool: &mut BlockPool) -> Vec<f32> {
        (**self).forward_paged_step(tok, cache, pool)
    }
}

/// Причина завершения генерации последовательности.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// Достигнут лимит токенов генерации (`max_new_tokens`).
    Length,
    /// Сгенерирован стоп-токен (например, EOS или `<|endoftext|>`).
    Stop(usize),
}

/// Параметры генерации для отдельного запроса.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// Максимальное число генерируемых токенов.
    pub max_new_tokens: usize,
    /// Набор стоп-токенов, завершающих вывод.
    pub stop_tokens: Vec<usize>,
    /// Температура сэмплирования (0.0 — жадный выбор наиболее вероятного токена).
    pub temperature: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            max_new_tokens: 128,
            stop_tokens: Vec::new(),
            temperature: 0.0,
        }
    }
}

/// Текущая фаза выполнения запроса.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SequencePhase {
    /// Ожидает в очереди при нехватке свободных страниц в `BlockPool`.
    Waiting,
    /// Обработка промпта (prefill). Значение — индекс следующего необработанного токена промпта.
    Prefill(usize),
    /// Пошаговая авторегрессионная генерация новых токенов (decode).
    Decode,
    /// Генерация успешно завершена.
    Finished(FinishReason),
}

/// Состояние последовательности (запроса) внутри движка.
pub struct Sequence {
    pub id: u64,
    pub prompt: Vec<usize>,
    pub output: Vec<usize>,
    pub cache: PagedKvCache,
    pub params: SamplingParams,
    pub phase: SequencePhase,
    pub last_logits: Option<Vec<f32>>,
}

/// Результат одного шага планировщика для конкретной последовательности.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutput {
    pub id: u64,
    /// Новый сгенерированный токен (если шаг произвёл вывод).
    pub token: Option<usize>,
    /// Причина завершения, если запрос завершился на этом шаге.
    pub finish_reason: Option<FinishReason>,
}

/// Движок непрерывного батчинга (Continuous Batching Engine).
pub struct ContinuousBatchEngine<M: PagedForwardModel = Model> {
    pub model: M,
    pub pool: BlockPool,
    pub block_size: usize,
    pub max_batch_size: usize,
    /// Максимальное число токенов промпта, обрабатываемых за один шаг для одной последовательности (Chunked Prefill).
    pub max_prefill_per_step: usize,
    pub rng: tl_tensor::Rng,
    waiting: VecDeque<Sequence>,
    running: Vec<Sequence>,
    finished: Vec<Sequence>,
    next_id: u64,
}

impl<M: PagedForwardModel> ContinuousBatchEngine<M> {
    /// Создаёт движок с заданным пулом блоков и максимальным размером батча.
    pub fn new(
        model: M,
        num_blocks: usize,
        block_size: usize,
        max_batch_size: usize,
    ) -> Self {
        let n_kv = model.config().actual_n_kv_heads();
        let head_dim = model.config().head_dim();
        let pool = BlockPool::new(num_blocks, block_size, n_kv, head_dim);
        ContinuousBatchEngine {
            model,
            pool,
            block_size: block_size.max(1),
            max_batch_size: max_batch_size.max(1),
            max_prefill_per_step: 32,
            rng: tl_tensor::Rng::new(42),
            waiting: VecDeque::new(),
            running: Vec::new(),
            finished: Vec::new(),
            next_id: 1,
        }
    }

    /// Конструктор с параметрами по умолчанию (1024 блока по 16 токенов, до 16 запросов одновременно).
    pub fn with_defaults(model: M) -> Self {
        Self::new(model, 1024, DEFAULT_BLOCK_SIZE, 16)
    }

    /// Безопасно добавляет запрос с явно заданным идентификатором (например, ID сообщения в чате).
    pub fn try_add_request_with_id(&mut self, id: u64, prompt: &[usize], params: SamplingParams) -> Result<(), String> {
        if prompt.is_empty() {
            return Err("prompt must not be empty".to_string());
        }
        let cache = PagedKvCache::new(self.model.config(), self.block_size);
        let seq = Sequence {
            id,
            prompt: prompt.to_vec(),
            output: Vec::new(),
            cache,
            params,
            phase: SequencePhase::Waiting,
            last_logits: None,
        };
        self.waiting.push_back(seq);
        Ok(())
    }

    /// Безопасно добавляет новый запрос в очередь с автоматической генерацией ID.
    pub fn try_add_request(&mut self, prompt: &[usize], params: SamplingParams) -> Result<u64, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.try_add_request_with_id(id, prompt, params)?;
        Ok(id)
    }

    /// Добавляет новый запрос в очередь и возвращает его уникальный числовой идентификатор.
    pub fn add_request(&mut self, prompt: &[usize], params: SamplingParams) -> u64 {
        self.try_add_request(prompt, params).expect("add_request failed")
    }

    /// Отменяет запрос и немедленно освобождает его занятые страницы памяти обратно в BlockPool.
    pub fn cancel_request(&mut self, id: u64) -> bool {
        if let Some(pos) = self.waiting.iter().position(|s| s.id == id) {
            let mut seq = self.waiting.remove(pos).unwrap();
            seq.cache.release(&mut self.pool);
            return true;
        }
        if let Some(pos) = self.running.iter().position(|s| s.id == id) {
            let mut seq = self.running.remove(pos);
            seq.cache.release(&mut self.pool);
            return true;
        }
        false
    }

    /// Отменяет все ожидающие и активные запросы, освобождая все страницы в BlockPool.
    pub fn cancel_all(&mut self) {
        for mut seq in self.waiting.drain(..) {
            seq.cache.release(&mut self.pool);
        }
        for mut seq in self.running.drain(..) {
            seq.cache.release(&mut self.pool);
        }
    }

    /// Забирает и очищает завершённые последовательности из памяти.
    pub fn drain_finished(&mut self) -> Vec<Sequence> {
        std::mem::take(&mut self.finished)
    }

    /// Возвращает число запросов в очереди ожидания.
    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// Возвращает число активных запросов, генерируемых прямо сейчас.
    pub fn running_count(&self) -> usize {
        self.running.len()
    }

    /// Возвращает число свободных страниц в `BlockPool`.
    pub fn free_blocks(&self) -> usize {
        self.pool.num_free()
    }

    /// Проверяет, есть ли активные или ожидающие запросы.
    pub fn has_pending(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Возвращает сгенерированные токены для завершившегося запроса.
    pub fn get_finished_output(&self, id: u64) -> Option<&[usize]> {
        self.finished.iter().find(|s| s.id == id).map(|s| s.output.as_slice())
    }

    /// Выбирает следующий токен: жадный выбор при `temperature <= 0.0`
    /// или вероятностное (мультиномиальное) сэмплирование с температурным масштабированием при `temperature > 0.0`.
    pub fn sample_token(rng: &mut tl_tensor::Rng, logits: &[f32], output: &[usize], temperature: f32) -> usize {
        if temperature <= 0.0 {
            return greedy_no_repeat(logits, output);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / temperature;
        let mut exps: Vec<f32> = Vec::with_capacity(logits.len());
        let mut sum = 0.0f32;
        for &l in logits {
            let e = ((l - max_l) * inv_t).exp();
            exps.push(e);
            sum += e;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return greedy_no_repeat(logits, output);
        }
        let r = rng.next_f32() * sum;
        let mut acc = 0.0f32;
        for (i, &p) in exps.iter().enumerate() {
            acc += p;
            if r <= acc {
                return i;
            }
        }
        logits.len().saturating_sub(1)
    }

    /// Выполняет один такт (шаг) планировщика:
    /// 1. Принимает новые запросы из очереди `waiting` при наличии свободных блоков.
    /// 2. Продвигает активные запросы на 1 шаг (prefill чанка или декодирование токена).
    /// 3. Немедленно освобождает память завершившихся запросов обратно в `BlockPool`.
    pub fn step(&mut self) -> Vec<StepOutput> {
        let mut outputs = Vec::new();

        // 1. Прием новых запросов из очереди ожидания
        while self.running.len() < self.max_batch_size && !self.waiting.is_empty() {
            // Для старта запроса нужно хотя бы 2 свободных блока
            if self.pool.num_free() < 2 {
                break;
            }
            if let Some(mut seq) = self.waiting.pop_front() {
                seq.phase = SequencePhase::Prefill(0);
                self.running.push(seq);
            }
        }

        // 2. Выполнение одного шага вычислений для каждой активной последовательности
        for seq in &mut self.running {
            match seq.phase {
                SequencePhase::Waiting => {
                    // Остаётся в ожидании
                }
                SequencePhase::Prefill(mut idx) => {
                    let chunk_end = (idx + self.max_prefill_per_step).min(seq.prompt.len());
                    let mut last_l = Vec::new();

                    while idx < chunk_end {
                        let tok = seq.prompt[idx];
                        last_l = self.model.forward_paged_step(tok, &mut seq.cache, &mut self.pool);
                        idx += 1;
                    }

                    if idx < seq.prompt.len() {
                        seq.phase = SequencePhase::Prefill(idx);
                        outputs.push(StepOutput {
                            id: seq.id,
                            token: None,
                            finish_reason: None,
                        });
                    } else {
                        // Prefill полностью завершён, проверяем лимит и генерируем первый токен ответа
                        seq.last_logits = Some(last_l.clone());
                        if seq.params.max_new_tokens == 0 {
                            seq.phase = SequencePhase::Finished(FinishReason::Length);
                            outputs.push(StepOutput {
                                id: seq.id,
                                token: None,
                                finish_reason: Some(FinishReason::Length),
                            });
                            continue;
                        }
                        let next_tok = Self::sample_token(&mut self.rng, &last_l, &seq.output, seq.params.temperature);

                        if seq.params.stop_tokens.contains(&next_tok) {
                            seq.phase = SequencePhase::Finished(FinishReason::Stop(next_tok));
                            outputs.push(StepOutput {
                                id: seq.id,
                                token: None,
                                finish_reason: Some(FinishReason::Stop(next_tok)),
                            });
                        } else {
                            seq.output.push(next_tok);
                            if seq.output.len() >= seq.params.max_new_tokens {
                                seq.phase = SequencePhase::Finished(FinishReason::Length);
                                outputs.push(StepOutput {
                                    id: seq.id,
                                    token: Some(next_tok),
                                    finish_reason: Some(FinishReason::Length),
                                });
                            } else {
                                seq.phase = SequencePhase::Decode;
                                outputs.push(StepOutput {
                                    id: seq.id,
                                    token: Some(next_tok),
                                    finish_reason: None,
                                });
                            }
                        }
                    }
                }
                SequencePhase::Decode => {
                    let last_tok = *seq.output.last().unwrap();
                    let logits = self.model.forward_paged_step(last_tok, &mut seq.cache, &mut self.pool);
                    seq.last_logits = Some(logits.clone());
                    let next_tok = Self::sample_token(&mut self.rng, &logits, &seq.output, seq.params.temperature);

                    if seq.params.stop_tokens.contains(&next_tok) {
                        seq.phase = SequencePhase::Finished(FinishReason::Stop(next_tok));
                        outputs.push(StepOutput {
                            id: seq.id,
                            token: None,
                            finish_reason: Some(FinishReason::Stop(next_tok)),
                        });
                    } else {
                        seq.output.push(next_tok);
                        if seq.output.len() >= seq.params.max_new_tokens {
                            seq.phase = SequencePhase::Finished(FinishReason::Length);
                            outputs.push(StepOutput {
                                id: seq.id,
                                token: Some(next_tok),
                                finish_reason: Some(FinishReason::Length),
                            });
                        } else {
                            outputs.push(StepOutput {
                                id: seq.id,
                                token: Some(next_tok),
                                finish_reason: None,
                            });
                        }
                    }
                }
                SequencePhase::Finished(_) => {}
            }
        }

        // 3. Немедленное освобождение памяти завершившихся запросов в BlockPool
        let mut still_running = Vec::with_capacity(self.running.len());
        for mut seq in self.running.drain(..) {
            if matches!(seq.phase, SequencePhase::Finished(_)) {
                // Все блоки возвращаются в общий пул
                seq.cache.release(&mut self.pool);
                self.finished.push(seq);
            } else {
                still_running.push(seq);
            }
        }
        self.running = still_running;

        // Ограничиваем историю завершённых запросов в RAM для серверов 24/7 (O(1) RAM)
        if self.finished.len() > 128 {
            let drop_count = self.finished.len() - 128;
            self.finished.drain(0..drop_count);
        }

        outputs
    }

    /// Запускает планировщик до полного завершения всех запросов (ожидающих и активных).
    pub fn run_all(&mut self) -> Vec<StepOutput> {
        let mut all_outputs = Vec::new();
        while self.has_pending() {
            let step_out = self.step();
            all_outputs.extend(step_out);
        }
        all_outputs
    }
}

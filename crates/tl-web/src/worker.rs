//! Поток модели с поддержкой Continuous Batching (итерационного планировщика).
//!
//! Несколько пользователей могут задавать вопросы параллельно:
//! на каждом шаге итерации все активные запросы генерируют по одному токену
//! в общем цикле, отдавая потоковый UTF-8 вывод клиентам без взаимных блокировок.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tl_model::{greedy_no_repeat, QuantizedSession, Session};
use tl_rag::qa::compress;
use tl_rag::{expand_query, Answerer, DialogueMemory, Index, ModelBackend, OwnModel, SystemTool};
use tl_web_api::{ChatEvent, ChatMessage, Source};
use tokio::sync::{broadcast, oneshot};

use crate::COLLECTION;

static MEMORY: OnceLock<DialogueMemory> = OnceLock::new();

pub fn memory() -> &'static DialogueMemory {
    MEMORY.get_or_init(|| DialogueMemory::new("data/store/dialogue_history.jsonl", 10))
}

enum ActiveSession<'a> {
    Full(Session<'a>),
    Quant(QuantizedSession<'a>),
}

impl<'a> ActiveSession<'a> {
    fn feed(&mut self, new_tokens: &[usize]) -> Vec<f32> {
        match self {
            Self::Full(s) => s.feed(new_tokens),
            Self::Quant(s) => s.feed(new_tokens),
        }
    }
}

pub enum Job {
    Ask { id: u64 },
    Cancel { id: u64 },
    CancelAll,
    SetModel { path: String, reply: oneshot::Sender<Result<(), String>> },
}

pub struct Chat {
    pub history: Mutex<Vec<ChatMessage>>,
    pub events: broadcast::Sender<ChatEvent>,
    /// Путь модели, которая сейчас отвечает.
    pub model_path: Mutex<Option<String>>,
    /// Число активных генераций в текущем батче.
    pub active_count: AtomicUsize,
    /// Общее число сгенерированных токенов сервером.
    pub total_tokens: AtomicU64,
}

impl Chat {
    pub fn new(events: broadcast::Sender<ChatEvent>) -> Self {
        Chat {
            history: Mutex::new(Vec::new()),
            events,
            model_path: Mutex::new(None),
            active_count: AtomicUsize::new(0),
            total_tokens: AtomicU64::new(0),
        }
    }

    /// Меняет сообщение в истории и рассылает событие.
    fn update(&self, id: u64, event: ChatEvent, f: impl FnOnce(&mut ChatMessage)) {
        if let Some(m) = self.history.lock().unwrap().iter_mut().find(|m| m.id == id) {
            f(m);
        }
        let _ = self.events.send(event); // нет подписчиков — не страшно
    }

    fn finish(&self, id: u64, error: Option<String>) {
        let mut done = None;
        if let Some(m) = self.history.lock().unwrap().iter_mut().find(|m| m.id == id) {
            m.done = true;
            m.error = error;
            m.answer = m.answer.trim().to_string();
            done = Some(m.clone());
        }
        if let Some(m) = done {
            // Сохраняем в долговременную память диалога 24/7 (O(1) RAM)
            if m.error.is_none() && !m.answer.is_empty() {
                memory().push("user", &m.question);
                memory().push("assistant", &m.answer);
            }
            let _ = self.events.send(ChatEvent::Done(m));
        }
    }
}

/// Состояние одного активного запроса внутри continuous batch.
struct ActiveRequest {
    id: u64,
    session: ActiveSession<'static>,
    out_tokens: Vec<usize>,
    cur_logits: Vec<f32>,
    pending: Vec<u8>,
    max_tokens: usize,
    stop: Option<usize>,
    _started_at: Instant,
}

pub fn run(chat: Arc<Chat>, jobs: Receiver<Job>, index: Arc<Mutex<Index>>, initial_model: Option<String>) {
    let mut model_box: Option<Box<OwnModel>> = None;

    let load = |path: &str| -> Result<Box<OwnModel>, String> {
        let mut m = OwnModel::load_auto(path).map_err(|e| format!("{path}: {e}"))?;
        let names = index.lock().unwrap().operator_names(COLLECTION).map_err(|e| e.to_string())?;
        m.gate = tl_rag::gate::AnswerGate::load_default(names);
        Ok(Box::new(m))
    };

    if let Some(path) = initial_model {
        match load(&path) {
            Ok(m) => {
                eprintln!("model: {path}");
                *chat.model_path.lock().unwrap() = Some(path);
                model_box = Some(m);
            }
            Err(e) => eprintln!("could not load model: {e}"),
        }
    }

    let mut active: Vec<ActiveRequest> = Vec::new();

    loop {
        // 1. Приём новых заданий из очереди
        // Если батч пуст — блокируемся на recv() с 0% нагрузки на CPU в простое.
        // Если в батче есть активные генерации — опрашиваем через try_recv().
        let next_job = if active.is_empty() {
            match jobs.recv() {
                Ok(j) => Some(j),
                Err(_) => break, // канал закрыт, сервер выключается
            }
        } else {
            jobs.try_recv().ok()
        };

        if let Some(job) = next_job {
            match job {
                Job::SetModel { path, reply } => {
                    // Отменяем все активные генерации на старой модели
                    for req in active.drain(..) {
                        chat.finish(req.id, Some("модель была переключена".into()));
                    }
                    chat.active_count.store(0, Ordering::Relaxed);
                    let result = load(&path).map(|m| {
                        *chat.model_path.lock().unwrap() = Some(path.clone());
                        model_box = Some(m);
                    });
                    let _ = reply.send(result);
                }
                Job::Cancel { id } => {
                    if let Some(pos) = active.iter().position(|r| r.id == id) {
                        let req = active.remove(pos);
                        chat.finish(req.id, Some("генерация отменена".into()));
                        chat.active_count.store(active.len(), Ordering::Relaxed);
                    }
                }
                Job::CancelAll => {
                    for req in active.drain(..) {
                        chat.finish(req.id, Some("генерация отменена".into()));
                    }
                    chat.active_count.store(0, Ordering::Relaxed);
                }
                Job::Ask { id } => {
                    let question = chat.history.lock().unwrap().iter().find(|m| m.id == id).map(|m| m.question.clone());
                    if let Some(question) = question {
                        match &model_box {
                            None => {
                                chat.finish(id, Some("модель не загружена: выберите её на вкладке «Модели»".to_string()));
                            }
                            Some(own_box) => {
                                let own: &'static OwnModel = unsafe { std::mem::transmute(&**own_box) };
                                match prepare_request(&chat, id, &question, own, &index) {
                                    Ok(Some(req)) => {
                                        active.push(req);
                                        chat.active_count.store(active.len(), Ordering::Relaxed);
                                    }
                                    Ok(None) => {} // Запрос уже завершён (например, отказ Answerer::refuses)
                                    Err(e) => {
                                        chat.finish(id, Some(e));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // 2. Итерационный шаг декодирования (1 токен для каждого активного запроса)
        let Some(own_box) = &model_box else {
            active.clear();
            chat.active_count.store(0, Ordering::Relaxed);
            continue;
        };
        let own: &OwnModel = own_box;

        let mut finished_indices = Vec::new();

        for (idx, req) in active.iter_mut().enumerate() {
            let next_tok = greedy_no_repeat(&req.cur_logits, &req.out_tokens);

            if Some(next_tok) == req.stop || req.out_tokens.len() >= req.max_tokens {
                // Сброс остатка UTF-8 буфера
                if !req.pending.is_empty() {
                    let text = String::from_utf8_lossy(&req.pending).into_owned();
                    chat.update(req.id, ChatEvent::Token { id: req.id, text: text.clone() }, |m| m.answer.push_str(&text));
                    req.pending.clear();
                }
                chat.finish(req.id, None);
                finished_indices.push(idx);
                continue;
            }

            req.out_tokens.push(next_tok);
            chat.total_tokens.fetch_add(1, Ordering::Relaxed);

            // UTF-8 защита многобайтовых символов
            req.pending.extend_from_slice(own.tok.token_bytes(next_tok as u32));
            let valid = match std::str::from_utf8(&req.pending) {
                Ok(s) => s.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => req.pending.len(),
            };
            if valid > 0 {
                let text = String::from_utf8_lossy(&req.pending[..valid]).into_owned();
                req.pending.drain(..valid);
                chat.update(req.id, ChatEvent::Token { id: req.id, text: text.clone() }, |m| m.answer.push_str(&text));
            }

            // Прямой шаг генерации 1 токена с KV-кэшем
            req.cur_logits = req.session.feed(&[next_tok]);
        }

        // Удаление завершившихся запросов (с конца вектора)
        for idx in finished_indices.into_iter().rev() {
            active.swap_remove(idx);
        }
        chat.active_count.store(active.len(), Ordering::Relaxed);
    }
}

/// Поиск, сборка промпта и префилл (инициализация сессии).
fn prepare_request(
    chat: &Chat,
    id: u64,
    question: &str,
    own: &'static OwnModel,
    index: &Mutex<Index>,
) -> Result<Option<ActiveRequest>, String> {
    // 0. Проверка системных инструментов агента (Tool Calling)
    let tool_call = SystemTool::parse(question).or_else(|| {
        let t = question.trim();
        if t == "/sysinfo" || t.eq_ignore_ascii_case("sysinfo") {
            Some(SystemTool::SysInfo)
        } else if t == "/ps" || t.eq_ignore_ascii_case("ps") {
            Some(SystemTool::Processes)
        } else if let Some(cmd) = t.strip_prefix("/exec ") {
            Some(SystemTool::Exec(cmd.to_string()))
        } else if let Some(path) = t.strip_prefix("/read ") {
            Some(SystemTool::ReadFile(path.to_string()))
        } else {
            None
        }
    });

    if let Some(tool) = tool_call {
        let res = tool.execute();
        let formatted = format!("🛠️ **[System Agent Tool: {}]**\n```\n{}\n```", res.tool_name, res.output.trim());
        chat.update(id, ChatEvent::Token { id, text: formatted.clone() }, |m| m.answer.push_str(&formatted));
        chat.finish(id, None);
        return Ok(None);
    }

    // индекс занят только на время поиска: вкладка «Данные» не ждёт генерацию ответа
    let (normalized, query, hits) = {
        let mut index = index.lock().unwrap();
        let normalized = index.names(COLLECTION).map_err(|e| e.to_string())?.normalize(question);
        let query = expand_query(&normalized);
        let hits = index.search(COLLECTION, &query, 6).map_err(|e| e.to_string())?;
        (normalized, query, hits)
    };
    if hits.is_empty() {
        return Err("в текстах игры ничего не нашлось. Это помощник по лору, а не собеседник: спросите о персонаже, \
                    месте или сцене, например «Какая раса у Амии?»"
            .into());
    }
    let (prompt, used) = own.prompt(&normalized, &query, &hits);
    let sources: Vec<Source> = used
        .iter()
        .enumerate()
        .map(|(i, h)| Source { n: i + 1, title: h.title.clone(), text: compress(&query, &h.text, own.source_words), canon: h.canon })
        .collect();
    let graph_relations = tl_rag::CANONICAL_GRAPH
        .synthesize_relation_paths(&normalized)
        .or_else(|| tl_rag::CANONICAL_GRAPH.synthesize_relation_paths(question))
        .map(|s| {
            let trimmed = s.trim_start_matches("[Связи графа: ").trim_end_matches(']');
            trimmed.split("; ").map(String::from).collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let model_name = chat.model_path.lock().unwrap().clone().unwrap_or_default();
    let event = ChatEvent::Sources {
        id,
        normalized: normalized.clone(),
        sources: sources.clone(),
        prompt: prompt.clone(),
        graph_relations: graph_relations.clone(),
    };
    chat.update(id, event, |m| {
        m.normalized = normalized.clone();
        m.sources = sources;
        m.prompt = prompt.clone();
        m.model = model_name;
        m.graph_relations = graph_relations;
    });

    // ответа в источниках нет — отказ без модели (её отказы ненадёжны: то выдумывает, то отказывается зря)
    if tl_rag::Answerer::refuses(own, &query, &used) {
        let text = if tl_rag::is_cyrillic_text(question) { tl_rag::qa::NO_ANSWER_RU } else { tl_rag::qa::NO_ANSWER_EN };
        chat.update(id, ChatEvent::Token { id, text: text.to_string() }, |m| m.answer.push_str(text));
        chat.finish(id, None);
        return Ok(None);
    }

    // Инициализация KV-кэша и префилл промпта
    let eot = own.tok.special_id("<|endoftext|>").map(|t| t as usize);
    let ids: Vec<usize> = own.tok.encode(&prompt).into_iter().map(|t| t as usize).collect();
    let mut session = match &own.backend {
        ModelBackend::Full(m) => ActiveSession::Full(Session::new(m)),
        ModelBackend::Quant(qm) => ActiveSession::Quant(QuantizedSession::new(qm)),
    };
    let cur_logits = session.feed(&ids);

    Ok(Some(ActiveRequest {
        id,
        session,
        out_tokens: Vec::new(),
        cur_logits,
        pending: Vec::new(),
        max_tokens: own.max_answer_tokens,
        stop: eot,
        _started_at: Instant::now(),
    }))
}

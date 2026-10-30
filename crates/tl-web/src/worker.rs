//! Поток модели. Тензоры построены на `Rc` и не переходят между потоками, поэтому модель
//! живёт здесь, а сервер присылает задания через канал. Каждое изменение чата
//! записывается в общую историю и рассылается всем открытым окнам.

use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

use tl_model::Session;
use tl_rag::qa::compress;
use tl_rag::{expand_query, Answerer, Index, OwnModel};
use tl_web_api::{ChatEvent, ChatMessage, Source};
use tokio::sync::{broadcast, oneshot};

use crate::COLLECTION;

pub enum Job {
    Ask { id: u64 },
    SetModel { path: String, reply: oneshot::Sender<Result<(), String>> },
}

pub struct Chat {
    pub history: Mutex<Vec<ChatMessage>>,
    pub events: broadcast::Sender<ChatEvent>,
    /// Путь модели, которая сейчас отвечает.
    pub model_path: Mutex<Option<String>>,
}

impl Chat {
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
            let _ = self.events.send(ChatEvent::Done(m));
        }
    }
}

pub fn run(chat: Arc<Chat>, jobs: Receiver<Job>, index: Arc<Mutex<Index>>, initial_model: Option<String>) {
    let mut model: Option<OwnModel> = None;
    // с моделью — классификатор «есть ли ответ» (data/models/gate.tlb, если есть)
    let load = |path: &str| {
        let mut m = OwnModel::load_auto(path).map_err(|e| format!("{path}: {e}"))?;
        let names = index.lock().unwrap().operator_names(COLLECTION).map_err(|e| e.to_string())?;
        m.gate = tl_rag::gate::AnswerGate::load_default(names);
        Ok::<OwnModel, String>(m)
    };
    if let Some(path) = initial_model {
        match load(&path) {
            Ok(m) => {
                eprintln!("model: {path}");
                model = Some(m);
                *chat.model_path.lock().unwrap() = Some(path);
            }
            Err(e) => eprintln!("could not load model: {e}"),
        }
    }

    for job in jobs {
        match job {
            Job::SetModel { path, reply } => {
                let result = load(&path).map(|m| {
                    model = Some(m);
                    *chat.model_path.lock().unwrap() = Some(path.clone());
                });
                let _ = reply.send(result);
            }
            Job::Ask { id } => {
                let question = chat.history.lock().unwrap().iter().find(|m| m.id == id).map(|m| m.question.clone());
                let Some(question) = question else { continue };
                let error = match &model {
                    None => Some("модель не загружена: выберите её на вкладке «Модели»".to_string()),
                    Some(m) => answer(&chat, id, &question, m, &index).err(),
                };
                chat.finish(id, error);
            }
        }
    }
}

/// Поиск, промпт и генерация с рассылкой каждого куска ответа.
fn answer(chat: &Chat, id: u64, question: &str, own: &OwnModel, index: &Mutex<Index>) -> Result<(), String> {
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
        return Ok(());
    }

    // жадная генерация с KV-кэшем и Prompt Lookup (спекулятивный суффиксный поиск);
    // текст отдаём кусками, не разрывая UTF-8-символы
    let eot = own.tok.special_id("<|endoftext|>").map(|t| t as usize);
    let ids: Vec<usize> = own.tok.encode(&prompt).into_iter().map(|t| t as usize).collect();
    let mut session = Session::new(&own.model);
    session.feed(&ids);
    let mut pending: Vec<u8> = Vec::new();
    session.generate_with_lookup_cb(own.max_answer_tokens, eot, 3, 5, |next| {
        pending.extend_from_slice(own.tok.token_bytes(next as u32));
        let valid = match std::str::from_utf8(&pending) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => pending.len(),
        };
        if valid > 0 {
            let text = String::from_utf8_lossy(&pending[..valid]).into_owned();
            pending.drain(..valid);
            chat.update(id, ChatEvent::Token { id, text: text.clone() }, |m| m.answer.push_str(&text));
        }
    });
    if !pending.is_empty() {
        let text = String::from_utf8_lossy(&pending).into_owned();
        chat.update(id, ChatEvent::Token { id, text: text.clone() }, |m| m.answer.push_str(&text));
    }
    Ok(())
}

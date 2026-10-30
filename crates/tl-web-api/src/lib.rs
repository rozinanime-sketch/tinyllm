//! Типы, которыми обмениваются сервер `tl-web` и страница `tl-web-ui` (в JSON).

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// чат
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Source {
    /// Номер в ответе: [1], [2], ...
    pub n: usize,
    pub title: String,
    /// Текст источника так, как его увидела модель (после сжатия).
    pub text: String,
    pub canon: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: u64,
    pub question: String,
    /// Вопрос после замены русских имён («у Амии» -> «у Amiya»).
    pub normalized: String,
    /// Ответ; пока `done == false`, растёт по мере генерации.
    pub answer: String,
    pub sources: Vec<Source>,
    pub prompt: String,
    pub model: String,
    pub done: bool,
    pub error: Option<String>,
    /// Извлечённые из графа знаний лора реляционные цепочки (GraphRAG).
    #[serde(default)]
    pub graph_relations: Vec<String>,
}

/// События чата, общие для всех открытых окон (Server-Sent Events, JSON в поле data).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChatEvent {
    /// Вся история: первое событие после подключения.
    Snapshot(Vec<ChatMessage>),
    /// Задан вопрос (ответа ещё нет).
    Asked(ChatMessage),
    /// Источники найдены, промпт собран.
    Sources {
        id: u64,
        normalized: String,
        sources: Vec<Source>,
        prompt: String,
        #[serde(default)]
        graph_relations: Vec<String>,
    },
    /// Очередной кусок ответа.
    Token { id: u64, text: String },
    /// Ответ готов (или ошибка).
    Done(ChatMessage),
    /// История очищена.
    Cleared,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AskRequest {
    pub question: String,
}

// ---------------------------------------------------------------------------
// обучение
// ---------------------------------------------------------------------------

/// Запуск обучения: каталог с log.csv и чекпоинтами, плюс текстовый лог, если есть.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub name: String,
    pub has_log: bool,
    /// Идёт ли сейчас (лог обновлялся последние 2 минуты).
    pub active: bool,
    pub last_step: Option<usize>,
    pub best_val: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub step: usize,
    pub train_loss: Option<f32>,
    pub val_loss: Option<f32>,
}

// ---------------------------------------------------------------------------
// модели
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub path: String,
    pub params: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub context: usize,
    pub vocab: usize,
    pub size_mb: f32,
    /// Отвечает ли сейчас в чате.
    pub active: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectModel {
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QaReport {
    pub path: String,
    pub total: usize,
    pub exact: usize,
    pub positives: usize,
    pub cited_right: usize,
    pub negatives: usize,
    pub refused_right: usize,
    /// Вид вопроса -> (верно, всего).
    pub by_kind: Vec<(String, usize, usize)>,
    /// (вопрос, ожидалось, получилось).
    pub mistakes: Vec<(String, String, String)>,
}

// ---------------------------------------------------------------------------
// данные
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollectionStats {
    pub collection: String,
    pub source: String,
    pub documents: i64,
    pub chars: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String,
    pub text: String,
    pub score: f32,
    pub canon: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Alias {
    pub alias: String,
    pub canonical: String,
    pub kind: String,
    pub verified: bool,
}

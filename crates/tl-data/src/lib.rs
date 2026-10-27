//! tl-data: сбор текстов из разных источников в своё хранилище на файлах.
//!
//! Каждый источник реализует [`Source`] и отдаёт [`Document`]ы. [`Store`] сохраняет их
//! в `documents.jsonl`. Повторный сбор обновляет записи, а не дублирует их.

pub mod arknights;
mod store;
pub mod wiki;

pub use store::{Alias, Stats, Store};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Один документ: глава сюжета, досье персонажа, страница документации и т. п.
#[derive(Clone, Debug)]
pub struct Document {
    /// Тематическая коллекция, по которой потом ищем: "arknights", "rust-docs", ...
    pub collection: String,
    /// Откуда взят: "gamedata", "wiki", "reddit", ...
    pub source: String,
    /// Стабильный идентификатор внутри коллекции (по нему повторный сбор обновляет запись).
    pub external_id: String,
    pub title: String,
    pub url: Option<String>,
    /// Официальный канон (true) или мнения и теории (false).
    pub canon: bool,
    pub lang: String,
    /// Всё остальное, что может пригодиться для фильтрации (глава, персонаж, ...).
    pub metadata: serde_json::Value,
    pub body: String,
}

/// Источник документов.
pub trait Source {
    fn name(&self) -> &str;
    fn documents(&self) -> Result<Vec<Document>>;
}

//! tl-data: сбор текстов из разных источников в своё хранилище на файлах.
//!
//! Каждый источник реализует [`Source`] и отдаёт [`Document`]ы. [`Store`] сохраняет их
//! в `documents.jsonl`. Повторный сбор обновляет записи, а не дублирует их.

pub mod arknights;
pub mod characters;
mod store;
pub mod wiki;

pub use store::{Alias, Stats, Store};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Шкала доверия к источнику (`metadata.trust`): чем меньше число, тем больше доверия.
/// Новый источник получает уровень до того, как попадёт в хранилище.
pub mod trust {
    /// Сама игра: выгрузка клиента (сюжет, досье, реплики, модули, навыки, враги...).
    pub const GAME: u8 = 1;
    /// Официальные тексты вне игры: сайты Yostar и Hypergryph, книга «Terra: A Journey».
    pub const OFFICIAL: u8 = 2;
    /// Вики (пока только русские названия, сверенные с игрой).
    pub const WIKI: u8 = 3;
    /// Адаптации и сборники: комиксы, антологии, аниме — детали могут отличаться от игры.
    pub const ADAPTATION: u8 = 4;
    /// Всё остальное: теории, пересказы, мнения (canon = false).
    pub const OTHER: u8 = 5;
}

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
    /// Официальный канон (true) или мнения и теории (false). Подробнее — `metadata.trust`
    /// (см. [`trust`]): у канона 1–2, у адаптаций 4, у теорий 5.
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

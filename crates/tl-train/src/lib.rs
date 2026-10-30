//! tl-train: подготовка данных, цикл обучения и генерация текста.

pub mod data;
pub mod orpo;
pub mod sample;
pub mod sft;
pub mod trainer;

pub use data::{prepare, Batch, Batches, CopyTask, Mix, TokenData, Windows};
pub use orpo::{
    load_preference_jsonl, log_odds, orpo_forward, orpo_loss, PreferenceExample, TokenizedPreference,
};
pub use sample::{generate, Sampler};
pub use sft::{eval_qa, load_jsonl, QaMetrics, SftData, SftExample};
pub use trainer::{train, TrainConfig};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

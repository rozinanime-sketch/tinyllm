//! tl-train: подготовка данных, цикл обучения и генерация текста.

pub mod data;
pub mod grpo;
pub mod orpo;
pub mod sample;
pub mod sft;
pub mod trainer;

pub use data::{prepare, Batch, Batches, CopyTask, Mix, TokenData, Windows};
pub use grpo::{
    accuracy_reward, compute_group_advantages, extract_answer, format_reward, generate_group_rollouts,
    grpo_completion_loss, GrpoConfig, GrpoRollout, load_grpo_prompts, token_log_prob,
};
pub use orpo::{
    load_preference_jsonl, log_odds, orpo_forward, orpo_loss, PreferenceExample, TokenizedPreference,
};
pub use sample::{generate, Sampler};
pub use sft::{eval_qa, load_jsonl, QaMetrics, SftData, SftExample};
pub use trainer::{train, train_grpo, GrpoTrainConfig, TrainConfig};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

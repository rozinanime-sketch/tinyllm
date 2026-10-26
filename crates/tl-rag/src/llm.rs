//! Генераторы ответов. Сейчас один: любой сервер с OpenAI-совместимым API
//! (Ollama, llama.cpp `llama-server`, облачные сервисы). Своя модель подключится
//! сюда же, когда её дообучим отвечать на вопросы.

use std::time::Duration;

use serde_json::{json, Value};

use crate::Result;

pub trait Generator {
    /// Короткое имя для логов: «ollama qwen2.5:3b» и т. п.
    fn name(&self) -> String;
    fn chat(&self, system: &str, user: &str, max_tokens: usize) -> Result<String>;
}

/// `POST {base_url}/chat/completions`, как у OpenAI.
pub struct OpenAiCompatible {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub temperature: f32,
}

impl Generator for OpenAiCompatible {
    fn name(&self) -> String {
        format!("{} @ {}", self.model, self.base_url)
    }

    fn chat(&self, system: &str, user: &str, max_tokens: usize) -> Result<String> {
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let mut req = ureq::post(&url).timeout(Duration::from_secs(600));
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": false,
        });
        let resp: Value = match req.send_json(body) {
            Ok(r) => r.into_json()?,
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                return Err(format!("LLM server returned {code}: {text}").into());
            }
            Err(e) => {
                return Err(format!(
                    "cannot reach LLM server at {}: {e}\n\
                     hint: install and start Ollama (sudo pacman -S ollama-cuda && sudo systemctl start ollama && \
                     ollama pull {}), or use --dry-run to only see the sources",
                    self.base_url, self.model
                )
                .into())
            }
        };
        resp["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.trim().to_string())
            .ok_or_else(|| format!("unexpected LLM response: {resp}").into())
    }
}

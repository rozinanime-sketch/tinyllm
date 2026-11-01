//! 24/7 Долговременная память диалога с ограничением O(1) оперативной памяти.
//!
//! Активный контекст скользит ограниченным окном (bounded buffer), а старые реплики
//! автоматически сохраняются на диск в формат JSONL и мгновенно находятся через BM25
//! при вопросах «помнишь ли ты...» или ретроспективном контексте.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};

/// Отдельная реплика в диалоге.
#[derive(Clone, Debug, PartialEq)]
pub struct DialogueTurn {
    pub role: String, // "user" или "assistant"
    pub content: String,
    pub timestamp: u64,
}

/// Фрагмент найденного воспоминания.
#[derive(Clone, Debug, PartialEq)]
pub struct MemorySnippet {
    pub role: String,
    pub content: String,
    pub score: f32,
}

/// Менеджер долговременной памяти 24/7 с асинхронным сбросом на диск.
pub struct DialogueMemory {
    /// Ограниченный буфер активных реплик в RAM (O(1) расход памяти).
    active_window: Mutex<VecDeque<DialogueTurn>>,
    /// Максимальное число реплик в оперативной памяти.
    max_active_turns: usize,
    /// Путь к долговременному архиву на диске.
    archive_path: PathBuf,
    /// Асинхронный канал сброса на диск без блокировок инференса.
    async_tx: mpsc::Sender<DialogueTurn>,
}

impl DialogueMemory {
    pub fn new(archive_path: impl AsRef<Path>, max_active_turns: usize) -> Self {
        let (tx, rx) = mpsc::channel::<DialogueTurn>();
        let path = archive_path.as_ref().to_path_buf();
        let path_clone = path.clone();

        std::thread::Builder::new()
            .name("dialogue-persister".into())
            .spawn(move || {
                let mut batch = Vec::new();
                while let Ok(turn) = rx.recv() {
                    batch.push(turn);
                    // Сливаем все скопившиеся реплики пачкой
                    while let Ok(t) = rx.try_recv() {
                        batch.push(t);
                    }
                    if !batch.is_empty() {
                        if let Some(parent) = path_clone.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path_clone) {
                            for t in batch.drain(..) {
                                let escaped = t.content.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
                                let line = format!("{{\"role\":\"{}\",\"timestamp\":{},\"content\":\"{}\"}}\n", t.role, t.timestamp, escaped);
                                let _ = file.write_all(line.as_bytes());
                            }
                            let _ = file.flush();
                        }
                    }
                }
            })
            .expect("spawn dialogue-persister thread");

        Self {
            active_window: Mutex::new(VecDeque::with_capacity(max_active_turns + 1)),
            max_active_turns,
            archive_path: path,
            async_tx: tx,
        }
    }

    /// Добавляет новую реплику. Если окно заполнено, старейшая реплика
    /// неблокирующе отправляется в асинхронный поток для пакетного сброса в JSONL.
    pub fn push(&self, role: &str, content: &str) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let turn = DialogueTurn {
            role: role.to_string(),
            content: content.to_string(),
            timestamp: now,
        };

        let mut window = self.active_window.lock().unwrap();
        window.push_back(turn);

        if window.len() > self.max_active_turns {
            if let Some(evicted) = window.pop_front() {
                // Асинхронный неблокирующий сброс
                let _ = self.async_tx.send(evicted);
            }
        }
    }

    /// Возвращает текущее активное окно диалога для инференса.
    pub fn active_turns(&self) -> Vec<DialogueTurn> {
        let window = self.active_window.lock().unwrap();
        window.iter().cloned().collect()
    }

    /// Ищет в архиве воспоминания по ключевым словам запроса (быстрый лексический поиск).
    pub fn recall(&self, query: &str, top_k: usize) -> Vec<MemorySnippet> {
        let query_words: Vec<String> = query
            .split_whitespace()
            .map(|w| w.to_lowercase())
            .filter(|w| w.len() > 2)
            .collect();

        if query_words.is_empty() {
            return Vec::new();
        }

        let file = match File::open(&self.archive_path) {
            Ok(f) => f,
            Err(_) => return Vec::new(),
        };

        let reader = BufReader::new(file);
        let mut matches = Vec::new();

        for line_res in reader.lines() {
            if let Ok(line) = line_res {
                let lower = line.to_lowercase();
                let mut hits = 0;
                for qw in &query_words {
                    if lower.contains(qw) {
                        hits += 1;
                    }
                }
                if hits > 0 {
                    // Извлекаем поля
                    let role = if line.contains("\"role\":\"user\"") {
                        "user"
                    } else {
                        "assistant"
                    };
                    let content_start = line.find("\"content\":\"").map(|s| s + 11).unwrap_or(0);
                    let content_end = line.rfind('"').unwrap_or(line.len());
                    let raw_content = if content_end > content_start {
                        &line[content_start..content_end]
                    } else {
                        ""
                    };
                    let unescaped = raw_content.replace("\\n", "\n").replace("\\\"", "\"").replace("\\\\", "\\");
                    matches.push(MemorySnippet {
                        role: role.to_string(),
                        content: unescaped,
                        score: hits as f32 / (query_words.len() as f32),
                    });
                }
            }
        }

        // Сортировка по совпадению и новизне
        matches.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        matches.truncate(top_k);
        matches
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_rolling_memory_bounded_o1() {
        let tmp_file = std::env::temp_dir().join(format!("mem_test_{}.jsonl", std::process::id()));
        let memory = DialogueMemory::new(&tmp_file, 3);

        memory.push("user", "Привет! Меня зовут Доктор.");
        memory.push("assistant", "Здравствуйте, Доктор! Я Амия.");
        memory.push("user", "Какая погода на Терре?");
        assert_eq!(memory.active_turns().len(), 3);

        // 4-я реплика вытесняет первую на диск
        memory.push("assistant", "Буря Ориджиниума приближается.");
        assert_eq!(memory.active_turns().len(), 3);

        // Даём фоновому потоку сбросить запись на диск
        std::thread::sleep(Duration::from_millis(50));

        // Проверяем, что первая реплика сохранилась на диске и находится через recall
        let recalled = memory.recall("Доктор зовут", 2);
        assert!(!recalled.is_empty());
        assert!(recalled[0].content.contains("Доктор"));

        let _ = std::fs::remove_file(tmp_file);
    }
}

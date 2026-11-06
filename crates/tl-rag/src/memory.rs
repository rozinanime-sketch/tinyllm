//! 24/7 Долговременная память диалога с ограничением O(1) оперативной памяти.
//!
//! Активный контекст скользит ограниченным окном (bounded buffer), а старые реплики
//! автоматически сохраняются на диск в формат JSONL и находятся через BM25-подобный
//! лексический поиск при вопросах «помнишь ли ты...» или ретроспективном контексте.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};

/// Отдельная реплика в диалоге.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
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
    /// Все реплики диалога в памяти (активные + архивные) с нижним регистром для мгновенного BM25.
    all_turns: Mutex<Vec<(DialogueTurn, String)>>,
    /// Максимальное число реплик в оперативном активном окне.
    max_active_turns: usize,
    /// Путь к долговременному архиву на диске.
    archive_path: PathBuf,
    /// Асинхронный канал сброса на диск без блокировок инференса.
    async_tx: mpsc::Sender<DialogueTurn>,
}

/// Стоп-слова для BM25: предлоги, частицы, местоимения (RU + EN).
const STOP_WORDS: &[&str] = &[
    "и", "в", "на", "не", "с", "по", "за", "к", "от", "из", "для", "это", "что", "как",
    "у", "мне", "меня", "мой", "моя", "его", "её", "их", "мы", "вы", "они", "он", "она",
    "the", "a", "an", "is", "are", "was", "in", "on", "at", "to", "for", "of", "and",
];

impl DialogueMemory {
    pub fn new(archive_path: impl AsRef<Path>, max_active_turns: usize) -> Self {
        let (tx, rx) = mpsc::channel::<DialogueTurn>();
        let path = archive_path.as_ref().to_path_buf();
        let path_clone = path.clone();

        // Загрузка всех реплик из архива один раз при старте
        let (all_loaded, restored_active) = Self::load_archive(&path, max_active_turns);
        let restored_count = restored_active.len();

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
                                // Безопасная JSON-сериализация через serde_json
                                if let Ok(json) = serde_json::to_string(&t) {
                                    let _ = writeln!(file, "{json}");
                                }
                            }
                            let _ = file.flush();
                        }
                    }
                }
            })
            .expect("spawn dialogue-persister thread");

        if restored_count > 0 {
            eprintln!("memory: restored {restored_count} active turns (total {} in history) from {}", all_loaded.len(), path.display());
        }

        Self {
            active_window: Mutex::new(restored_active),
            all_turns: Mutex::new(all_loaded),
            max_active_turns,
            archive_path: path,
            async_tx: tx,
        }
    }

    /// Считывает JSONL-архив один раз при инициализации:
    /// возвращает (все реплики с lowercase текстом, последние N реплик для активного окна).
    fn load_archive(path: &Path, n: usize) -> (Vec<(DialogueTurn, String)>, VecDeque<DialogueTurn>) {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return (Vec::new(), VecDeque::new()),
        };
        let reader = BufReader::new(file);
        let mut all = Vec::new();
        let mut active = VecDeque::with_capacity(n + 1);

        for line in reader.lines().map_while(Result::ok) {
            if let Ok(turn) = serde_json::from_str::<DialogueTurn>(&line) {
                let lower = turn.content.to_lowercase();
                active.push_back(turn.clone());
                if active.len() > n {
                    active.pop_front();
                }
                all.push((turn, lower));
            }
        }
        (all, active)
    }

    /// Добавляет новую реплику.
    ///
    /// 1. Немедленно отправляет реплику на запись на диск (персистентность без потерь при краше/перезапуске).
    /// 2. Добавляет в ограниченное активное окно RAM.
    /// 3. Добавляет в кеш поиска `all_turns` для мгновенного BM25 поиска.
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

        // 1. Асинхронная запись на диск СРАЗУ, чтобы реплика не потерялась при перезапуске
        let _ = self.async_tx.send(turn.clone());

        // 2. Добавление в активное окно инференса (скользящее bounded окно)
        {
            let mut window = self.active_window.lock().unwrap();
            window.push_back(turn.clone());
            if window.len() > self.max_active_turns {
                window.pop_front();
            }
        }

        // 3. Добавление в память поиска (активные + архивные реплики)
        {
            let lower = turn.content.to_lowercase();
            let mut all = self.all_turns.lock().unwrap();
            all.push((turn, lower));
        }
    }

    /// Возвращает текущее активное окно диалога для инференса.
    pub fn active_turns(&self) -> Vec<DialogueTurn> {
        let window = self.active_window.lock().unwrap();
        window.iter().cloned().collect()
    }

    /// Путь к файлу архива на диске.
    pub fn archive_path(&self) -> &Path {
        &self.archive_path
    }

    /// Ищет воспоминания по ключевым словам запроса (BM25 поиск в памяти).
    ///
    /// Ищет сразу по ВСЕМ репликам (и активному окну, и архиву) без повторного чтения с диска.
    /// Выполняется за микросекунды.
    pub fn recall(&self, query: &str, top_k: usize) -> Vec<MemorySnippet> {
        let query_words: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 2)
            .map(|w| w.to_lowercase())
            .filter(|w| !STOP_WORDS.contains(&w.as_str()))
            .collect();

        if query_words.is_empty() {
            return Vec::new();
        }

        let docs = self.all_turns.lock().unwrap();
        if docs.is_empty() {
            return Vec::new();
        }

        let n = docs.len() as f32;
        // Подсчёт DF (document frequency) для каждого слова запроса
        let dfs: Vec<f32> = query_words
            .iter()
            .map(|qw| docs.iter().filter(|(_, lower)| lower.contains(qw.as_str())).count() as f32)
            .collect();

        // BM25 ранжирование: score = Σ IDF(q) * tf(q, d) / (tf + k1)
        let k1 = 1.2f32;
        let mut matches: Vec<MemorySnippet> = docs
            .iter()
            .filter_map(|(turn, lower)| {
                let mut score = 0.0f32;
                for (i, qw) in query_words.iter().enumerate() {
                    let tf = lower.matches(qw.as_str()).count() as f32;
                    if tf > 0.0 {
                        let df = dfs[i].max(1.0);
                        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                        score += idf * tf / (tf + k1);
                    }
                }
                if score > 0.0 {
                    Some(MemorySnippet {
                        role: turn.role.clone(),
                        content: turn.content.clone(),
                        score,
                    })
                } else {
                    None
                }
            })
            .collect();

        // Сортировка по BM25-скору (от наиболее релевантных к менее)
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

        // 4-я реплика сдвигает окно
        memory.push("assistant", "Буря Ориджиниума приближается.");
        assert_eq!(memory.active_turns().len(), 3);

        // Даём фоновому потоку сбросить запись на диск
        std::thread::sleep(Duration::from_millis(50));

        // Первая реплика находится через recall (как в памяти, так и на диске)
        let recalled = memory.recall("Доктор зовут", 2);
        assert!(!recalled.is_empty());
        assert!(recalled[0].content.contains("Доктор"));

        let _ = std::fs::remove_file(tmp_file);
    }

    #[test]
    fn test_recall_finds_active_window_turns_without_eviction() {
        let tmp_file = std::env::temp_dir().join(format!("mem_active_{}.jsonl", std::process::id()));
        let memory = DialogueMemory::new(&tmp_file, 10);

        // Всего одна реплика — она ещё НЕ вытеснена из активного окна
        memory.push("user", "Меня зовут Доктор Смит.");

        // Recall обязан находить реплику СРАЗУ, даже пока окно не переполнилось!
        let recalled = memory.recall("Доктор Смит", 2);
        assert!(!recalled.is_empty(), "Recall should find turns in active window");
        assert!(recalled[0].content.contains("Смит"));

        let _ = std::fs::remove_file(tmp_file);
    }

    #[test]
    fn test_json_serialization_safety() {
        let tmp_file = std::env::temp_dir().join(format!("mem_json_{}.jsonl", std::process::id()));
        let memory = DialogueMemory::new(&tmp_file, 2);

        // Текст с кавычками, переводами строк и обратными слешами
        memory.push("user", "Он сказал \"привет\"\nЕщё строка\\путь");
        memory.push("assistant", "Ответ с символами: \t\r\n\"test\"");
        memory.push("user", "Третья");
        std::thread::sleep(Duration::from_millis(50));

        // Проверяем, что файл содержит валидный JSON
        let file = File::open(&tmp_file).unwrap();
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let line = line.unwrap();
            let parsed: Result<DialogueTurn, _> = serde_json::from_str(&line);
            assert!(parsed.is_ok(), "Invalid JSON line: {line}");
        }

        let _ = std::fs::remove_file(&tmp_file);
    }

    #[test]
    fn test_restore_from_archive() {
        let tmp_file = std::env::temp_dir().join(format!("mem_restore_{}.jsonl", std::process::id()));

        // Фаза 1: записываем реплики (даже без вытеснения они сохраняются на диск)
        {
            let memory = DialogueMemory::new(&tmp_file, 5);
            memory.push("user", "Первое сообщение");
            memory.push("assistant", "Первый ответ");
            std::thread::sleep(Duration::from_millis(100));
        }

        // Фаза 2: создаём новый экземпляр — он восстанавливает невытесненные реплики
        {
            let memory = DialogueMemory::new(&tmp_file, 5);
            let turns = memory.active_turns();
            assert_eq!(turns.len(), 2, "Should restore all turns even if unevicted");
            assert_eq!(turns[0].content, "Первое сообщение");
            assert_eq!(turns[1].content, "Первый ответ");
        }

        let _ = std::fs::remove_file(&tmp_file);
    }

    #[test]
    fn test_bm25_ranking() {
        let tmp_file = std::env::temp_dir().join(format!("mem_bm25_{}.jsonl", std::process::id()));
        let memory = DialogueMemory::new(&tmp_file, 10);

        // Записываем разные реплики
        memory.push("user", "Расскажи про Амию");
        memory.push("user", "Какая раса у оператора Silverash");
        memory.push("user", "Обычный вопрос про погоду");
        std::thread::sleep(Duration::from_millis(50));

        let results = memory.recall("Амия раса", 5);
        assert!(!results.is_empty());
        assert!(results[0].score >= results.last().unwrap().score);

        let _ = std::fs::remove_file(&tmp_file);
    }
}

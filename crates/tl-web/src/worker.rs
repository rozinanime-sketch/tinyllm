//! Поток модели с поддержкой Continuous Batching (итерационного планировщика).
//!
//! Несколько пользователей могут задавать вопросы параллельно:
//! на каждом шаге итерации все активные запросы генерируют по одному токену
//! в общем цикле, отдавая потоковый UTF-8 вывод клиентам без взаимных блокировок.

use std::io::Write;
use std::path::PathBuf;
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

pub const MAX_CHAT_HISTORY: usize = 50;

pub struct Chat {
    pub history: Mutex<Vec<ChatMessage>>,
    pub events: broadcast::Sender<ChatEvent>,
    pub storage_path: Option<PathBuf>,
    pub max_history: usize,
    /// Путь модели, которая сейчас отвечает.
    pub model_path: Mutex<Option<String>>,
    /// Число активных генераций в текущем батче.
    pub active_count: AtomicUsize,
    /// Общее число сгенерированных токенов сервером.
    pub total_tokens: AtomicU64,
}

impl Chat {
    #[allow(dead_code)]
    pub fn new(events: broadcast::Sender<ChatEvent>) -> Self {
        Self::new_with_storage(events, None, MAX_CHAT_HISTORY).0
    }

    pub fn new_with_storage(
        events: broadcast::Sender<ChatEvent>,
        storage_path: Option<PathBuf>,
        max_history: usize,
    ) -> (Self, u64) {
        let mut loaded = Vec::new();
        let mut max_id = 0u64;

        if let Some(path) = &storage_path {
            if let Ok(file) = std::fs::File::open(path) {
                let reader = std::io::BufReader::new(file);
                for l in std::io::BufRead::lines(reader).map_while(Result::ok) {
                    if let Ok(msg) = serde_json::from_str::<ChatMessage>(&l) {
                        max_id = max_id.max(msg.id);
                        loaded.push(msg);
                    }
                }
            }
        }

        if loaded.len() > max_history {
            let drop_count = loaded.len() - max_history;
            loaded.drain(0..drop_count);
        }

        (
            Chat {
                history: Mutex::new(loaded),
                events,
                storage_path,
                max_history,
                model_path: Mutex::new(None),
                active_count: AtomicUsize::new(0),
                total_tokens: AtomicU64::new(0),
            },
            max_id,
        )
    }

    /// Добавляет сообщение в историю, ограничивая длину буфера в RAM.
    pub fn push(&self, msg: ChatMessage) {
        let mut h = self.history.lock().unwrap();
        h.push(msg);
        if h.len() > self.max_history {
            h.remove(0);
        }
    }

    /// Очищает историю и удаляет файл сохранения.
    pub fn clear(&self) {
        self.history.lock().unwrap().clear();
        if let Some(path) = &self.storage_path {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Сохраняет ограниченную историю чата на диск в формате JSONL.
    pub fn save_to_disk(&self) {
        let Some(path) = &self.storage_path else { return };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let hist = self.history.lock().unwrap();
        if let Ok(file) = std::fs::File::create(path) {
            let mut writer = std::io::BufWriter::new(file);
            for msg in hist.iter() {
                if let Ok(json) = serde_json::to_string(msg) {
                    let _ = writeln!(writer, "{json}");
                }
            }
            let _ = writer.flush();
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
            self.save_to_disk();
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

            // Детекция многотокенного зацикливания (период от 2 до 8 токенов повторен 3 раза подряд)
            let is_looping = req.out_tokens.len() >= 12 && (2..=8).any(|period| {
                let n = req.out_tokens.len();
                if n < 3 * period {
                    return false;
                }
                let tail = &req.out_tokens[n - period..];
                let mid = &req.out_tokens[n - 2 * period..n - period];
                let prev = &req.out_tokens[n - 3 * period..n - 2 * period];
                tail == mid && mid == prev
            });

            if Some(next_tok) == req.stop || req.out_tokens.len() >= req.max_tokens || is_looping {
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

/// Проверяет, является ли запрос приветствием или вопросом об имени/личности ассистента.
fn is_greeting_or_intro(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    let clean: String = lower.chars().filter(|c| c.is_alphanumeric() || c.is_whitespace()).collect();
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let greetings = [
        "привет", "здравствуй", "здравствуйте", "хай", "хеллоу", "ку", "салют", "добрый",
        "hello", "hi", "hey", "greetings",
    ];
    if words.len() <= 3 && words.iter().any(|w| greetings.contains(w)) {
        return true;
    }
    let intro_patterns = [
        "кто ты", "кто вы", "как тебя зовут", "как вас зовут", "ты кто", "вы кто",
        "who are you", "what is your name", "who are u",
    ];
    intro_patterns.iter().any(|p| clean.contains(p))
}

/// Проверяет, является ли запрос одиночной сущностью/именем (например: "Скади", "Талула", "Talulah", "Amiya").
fn is_single_entity_query(question: &str, normalized: &str) -> bool {
    let q_words: Vec<&str> = question.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).collect();
    if q_words.is_empty() || q_words.len() > 3 {
        return false;
    }
    let question_starters = [
        "кто", "что", "где", "когда", "почему", "зачем", "как", "сколько", "какой", "какая", "какое", "какие",
        "откуда", "чей", "чья", "чьё", "чьи",
        "who", "what", "where", "when", "why", "how", "which", "whose", "does", "is", "are", "was", "were", "can",
    ];
    if q_words.iter().any(|w| question_starters.contains(&w.to_lowercase().as_str())) {
        return false;
    }
    !normalized.trim().is_empty()
}

/// Извлекает латинское имя персонажа или название сцены из нормализованной строки
fn extract_target(normalized: &str) -> String {
    let mut words = Vec::new();
    for token in normalized.split_whitespace() {
        let clean = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
        if clean.chars().any(|c| c.is_ascii_alphabetic() || c.is_ascii_digit())
            && !clean.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
        {
            words.push(clean);
        }
    }
    words.join(" ")
}

/// Приводит русский вопрос пользователя к SFT-шаблону `[ru] <English query>`,
/// на котором обучалась модель, и разрешает полные имена сцен из найденных источников.
fn canonicalize_for_model(question: &str, normalized: &str, hits: &[tl_rag::Hit]) -> String {
    let lower = question.to_lowercase();
    let target = extract_target(normalized);

    // Вспомогательная функция для разрешения точного названия сцены из найденных источников
    let resolve_scene = |tgt: &str| -> String {
        let tgt_lower = tgt.to_lowercase();
        let tgt_dash = tgt_lower.replace(' ', "-");
        if let Some(hit) = hits.iter().find(|h| {
            let short = h.title.split_once(" — ").map_or(h.title.as_str(), |(_, r)| r).to_lowercase();
            short.contains(&tgt_lower) || (!tgt_dash.is_empty() && short.contains(&tgt_dash))
        }) {
            let short = hit.title.split_once(" — ").map_or(hit.title.as_str(), |(_, r)| r);
            short.to_string()
        } else if tgt_lower.contains("chernobog") || tgt_lower.contains("чернобог") {
            if let Some(hit) = hits.iter().find(|h| h.title.contains(" — ")) {
                let short = hit.title.split_once(" — ").map_or(hit.title.as_str(), |(_, r)| r);
                short.to_string()
            } else {
                tgt.to_string()
            }
        } else {
            tgt.to_string()
        }
    };

    // Если вопрос уже на английском и без кириллицы
    if !tl_rag::is_cyrillic_text(question) {
        if lower.contains("what happens in ") || lower.contains("summarize ") {
            if let Some(s) = lower.strip_prefix("what happens in ").or_else(|| lower.strip_prefix("summarize ")) {
                let clean_s = s.trim().trim_end_matches('?').trim();
                let full = resolve_scene(clean_s);
                return format!("What happens in {full}?");
            }
        }
        return normalized.to_string();
    }

    // 1. Сюжет сцены / операции: "что происходит в ...", "о чем ...", "перескажи ..."
    if lower.contains("происход")
        || lower.contains("случилось")
        || lower.contains("перескажи")
        || lower.contains("о чем")
        || lower.contains("о чём")
        || lower.contains("сюжет")
    {
        let effective_tgt = if target.is_empty() {
            if lower.contains("1 глав") || lower.contains("1-1") || lower.contains("первой глав") {
                "1-1 Isolated Island"
            } else if lower.contains("0 глав") || lower.contains("0-1") || lower.contains("пролог") {
                "0-1 Collapse"
            } else {
                ""
            }
        } else if (target == "1" || target.contains("1")) && (lower.contains("глав") || lower.contains("част")) {
            "1-1 Isolated Island"
        } else if (target == "0" || target.contains("0")) && (lower.contains("глав") || lower.contains("част")) {
            "0-1 Collapse"
        } else {
            &target
        };

        if !effective_tgt.is_empty() {
            let full_scene = resolve_scene(effective_tgt);
            return format!("[ru] What happens in {full_scene}?");
        }
    }

    // 2. Раса: "раса", "расы", "народ"
    if (lower.contains("рас") || lower.contains("народ")) && !target.is_empty() {
        return format!("[ru] What is {target}'s race?");
    }

    // 3. Рост: "рост", "высота", "сантиметров"
    if (lower.contains("рост") || lower.contains("высок") || lower.contains("сантиметр")) && !target.is_empty() {
        return format!("[ru] How tall is {target}?");
    }

    // 4. Место рождения / происхождение: "откуда", "где родился", "родина"
    if (lower.contains("откуда") || lower.contains("родин") || lower.contains("родил") || lower.contains("страна"))
        && !target.is_empty()
    {
        return format!("[ru] Where was {target} born?");
    }

    // 5. День рождения: "день рождения", "дата рождения", "родилась"
    if lower.contains("рождени") && !target.is_empty() {
        return format!("[ru] When is {target}'s birthday?");
    }

    // 6. Класс: "класс", "профессия"
    if (lower.contains("класс") || lower.contains("професси")) && !target.is_empty() {
        return format!("[ru] What class is {target}?");
    }

    // 7. Пол: "пол", "мужчина", "женщина", "парень", "девушка"
    if (lower.contains("пол") || lower.contains("мужчин") || lower.contains("женщин")) && !target.is_empty() {
        return format!("[ru] What is {target}'s gender?");
    }

    // 8. Боевой опыт: "боевой опыт", "опыт"
    if (lower.contains("опыт") || lower.contains("сражается")) && !target.is_empty() {
        return format!("[ru] How many years of combat experience does {target} have?");
    }

    // 9. Кто такой / расскажи про / одиночное имя: "кто такой", "расскажи"
    if (lower.contains("кто") || lower.contains("расскажи") || is_single_entity_query(question, normalized))
        && !target.is_empty()
    {
        return format!("[ru] Tell me about {target}.");
    }

    // Если шаблон не подошел, но есть латинская цель и мало слов — запрос о персонаже
    if !target.is_empty() && is_single_entity_query(question, normalized) {
        return format!("[ru] Tell me about {target}.");
    }

    // Дефолт для русского вопроса: префикс [ru]
    format!("[ru] {normalized}")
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
        } else {
            t.strip_prefix("/read ").map(|path| SystemTool::ReadFile(path.to_string()))
        }
    });

    if let Some(tool) = tool_call {
        let res = tool.execute();
        let formatted = format!("🛠️ **[System Agent Tool: {}]**\n```\n{}\n```", res.tool_name, res.output.trim());
        chat.update(id, ChatEvent::Token { id, text: formatted.clone() }, |m| m.answer.push_str(&formatted));
        chat.finish(id, None);
        return Ok(None);
    }

    // 0.1. Приветствие и представление ассистента (Amiya)
    if is_greeting_or_intro(question) {
        let greeting = if tl_rag::is_cyrillic_text(question) {
            "Здравствуйте, Доктор! Я Амия — лидер Rhodes Island. Я ваш помощник по миру Terra: знаю всё об операторах, их расах, биографиях, характеристиках, фракциях и сюжете игры. О ком или о чём вы хотите узнать?"
        } else {
            "Hello, Doctor! I am Amiya, leader of Rhodes Island. I am your lore assistant for Terra: ask me anything about operators, their races, files, backgrounds, factions, or story events!"
        };
        chat.update(id, ChatEvent::Token { id, text: greeting.to_string() }, |m| m.answer.push_str(greeting));
        chat.finish(id, None);
        return Ok(None);
    }

    // 0.2. Воспоминания из долговременной памяти (DialogueMemory recall через BM25)
    let lower_q = question.to_lowercase();
    if lower_q.contains("помниш") || lower_q.contains("что я говорил") || lower_q.contains("что я спрашивал") || lower_q.contains("наш разговор") {
        let mut recalled = memory().recall(question, 3);
        if recalled.is_empty() {
            // Если точных ключевых совпадений в архиве нет, берём недавние реплики из активного окна
            let active = memory().active_turns();
            recalled = active
                .iter()
                .rev()
                .take(4)
                .map(|t| tl_rag::MemorySnippet {
                    role: t.role.clone(),
                    content: t.content.clone(),
                    score: 1.0,
                })
                .collect();
        }
        if !recalled.is_empty() {
            let mut mem_resp = String::from("Да, Доктор, я помню наш недавний разговор:\n\n");
            for r in recalled.iter().rev() {
                let role_name = if r.role == "user" { "Доктор" } else { "Амия" };
                mem_resp.push_str(&format!("• {}: «{}»\n", role_name, r.content.trim()));
            }
            chat.update(id, ChatEvent::Token { id, text: mem_resp.clone() }, |m| m.answer.push_str(&mem_resp));
            chat.finish(id, None);
            return Ok(None);
        }
    }

    // индекс занят только на время поиска: вкладка «Данные» не ждёт генерацию ответа
    let (normalized, query, hits, _is_bare_entity) = {
        let mut index = index.lock().unwrap();
        let normalized = index.names(COLLECTION).map_err(|e| e.to_string())?.normalize(question);
        let is_bare_entity = is_single_entity_query(question, &normalized);
        let query = if is_bare_entity {
            format!("{normalized} profile")
        } else {
            expand_query(&normalized)
        };
        let mut hits = index.search(COLLECTION, &query, 10).unwrap_or_default();
        if is_bare_entity {
            let norm_lower = normalized.to_lowercase();
            let exact: Vec<_> = hits
                .iter()
                .filter(|h| h.title.to_lowercase().contains(&norm_lower) || h.text.to_lowercase().contains(&norm_lower))
                .cloned()
                .collect();
            if !exact.is_empty() {
                hits = exact;
            }
        }
        // Для карточек персонажей Character: <Name> нормализуем заголовок до Operator file: <Name>,
        // чтобы модель SFT однозначно воспринимала досье персонажа как досье оператора
        for h in &mut hits {
            if h.title.starts_with("Character: ") {
                h.title = h.title.replacen("Character: ", "Operator file: ", 1);
                h.text = h.text.replacen("Character: ", "Operator file: ", 1);
            }
        }
        hits.truncate(6);
        (normalized, query, hits, is_bare_entity)
    };

    let model_q = canonicalize_for_model(question, &normalized, &hits);

    let (prompt, used) = if hits.is_empty() {
        (format!("<|user|>\n{}\n<|assistant|>\n", question.trim()), Vec::new())
    } else {
        own.prompt(&model_q, &query, &hits)
    };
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

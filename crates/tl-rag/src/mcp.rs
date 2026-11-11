//! MCP (Model Context Protocol) сервер для Arknights Lore базы.
//!
//! Работает по протоколу JSON-RPC 2.0 через стандартный ввод/вывод (stdio).
//! Совместим с Claude CLI, Claude Code, Cursor, Codex, Zed и Antigravity.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

use serde_json::{json, Value};

use crate::expand_query;
use crate::index::Index;
use crate::names::Names;
use crate::rerank::Reranker;
use crate::Result;

pub fn run_mcp_server(store_path: &str, collection: &str) -> Result<()> {
    eprintln!("[MCP] Starting Arknights Lore MCP Server (store: {store_path}, collection: {collection})...");

    let mut index = Index::open(store_path)?;
    eprintln!("[MCP] Pre-warming BM25 index in memory...");
    let _ = index.collection(collection);

    // 1. Автоматическая загрузка обученного ранжировщика (tl-boost LambdaRank)
    let rerank_path = std::env::var("TL_RERANK").ok().or_else(|| {
        let candidates = [
            "/home/alex/Проекты/tinyllm/data/models/rerank-v7.tlb",
            "/home/alex/Проекты/tinyllm/data/models/rerank.tlb",
            "data/models/rerank-v7.tlb",
            "data/models/rerank.tlb",
        ];
        candidates.iter().find(|p| Path::new(p).exists()).map(|s| s.to_string())
    });

    if let Some(path) = &rerank_path {
        match Reranker::load(path) {
            Ok(r) => {
                eprintln!("[MCP] Loaded reranker model from: {path}");
                index.set_reranker(Some(r));
            }
            Err(e) => eprintln!("[MCP] Warning: Failed to load reranker from {path}: {e}"),
        }
    } else {
        eprintln!("[MCP] Running without reranker (pure BM25).");
    }

    // 2. Загрузка синонимов и соответствий имен (RU -> EN / CN)
    let names = match index.names(collection) {
        Ok(n) => {
            eprintln!("[MCP] Loaded alias normalizer with {} aliases.", n.len());
            Some(n)
        }
        Err(e) => {
            eprintln!("[MCP] Warning: Failed to load aliases: {e}");
            None
        }
    };

    eprintln!("[MCP] Ready! Listening on stdin for MCP JSON-RPC messages.");

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[MCP] Error reading stdin: {e}");
                break;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[MCP] Invalid JSON received: {e}");
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32700,
                        "message": "Parse error"
                    }
                });
                writeln!(stdout, "{}", serde_json::to_string(&err_resp)?)?;
                stdout.flush()?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

        // Обработка уведомлений (без id)
        if id.is_none() {
            if method == "notifications/initialized" {
                eprintln!("[MCP] Client initialized successfully.");
            }
            continue;
        }

        let req_id = id.unwrap();
        let resp = match method {
            "initialize" => handle_initialize(req_id),
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {}
            }),
            "tools/list" => handle_tools_list(req_id),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(Value::Null);
                handle_tool_call(req_id, params, &mut index, names.as_ref(), collection)
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {method}")
                }
            }),
        };

        writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
        stdout.flush()?;
    }

    eprintln!("[MCP] Server shutdown.");
    Ok(())
}

fn handle_initialize(id: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "tinyllm-arknights-lore",
                "version": "1.1.0"
            }
        }
    })
}

fn handle_tools_list(id: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "tools": [
                {
                    "name": "search_arknights_lore",
                    "description": "Умный многоязычный поиск по каноничной базе знаний Arknights (22 656 документов, 88 000 чанков). Автоматически преобразует русские имена в канонические английские/китайские, расширяет запрос терминами досье и использует обученный ранжировщик (tl-boost).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Поисковый запрос на русском, английском или китайском (например: 'Какая раса у Амии', 'Логос Банши', 'Кощей Урсус', 'Babel Theresa Doctor', '14章 慈悲灯塔')"
                            },
                            "k": {
                                "type": "integer",
                                "description": "Количество результатов (по умолчанию 5)"
                            }
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "get_story_scene",
                    "description": "Получить чистый текст сюжета/диалогов конкретной сцены или главы (например: 'R8-3', '0-1', 'JT8-2', 'level_main_08-03_beg', 'act16side_01'). Автоматически очищает технические теги движка ([Blocker], [PlaySound], [delay]), форматируя в чистый читаемый сценарий 'Имя: Реплика'.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "stage": {
                                "type": "string",
                                "description": "Код стадии или имя файла (например: 'R8-3', '0-1', 'WD-8', 'level_main_08-03_beg')"
                            },
                            "part": {
                                "type": "string",
                                "description": "Часть сцены: 'beg' (до боя), 'end' (после боя) или 'all' (обе, по умолчанию 'all')"
                            },
                            "filter": {
                                "type": "string",
                                "description": "Опциональный фильтр по имени говорящего или ключевому слову (например: 'Talulah', 'Old Woman', 'Ivan')"
                            }
                        },
                        "required": ["stage"]
                    }
                },
                {
                    "name": "verify_lore_fact",
                    "description": "Мгновенная проверка факта или ответ на вопрос по лору (например: 'Используются ли лошади в Урсусе?', 'Какая раса у Амии?', 'Кто такая Алина в Arknights?'). Возвращает структурированный вердикт и подтверждающие цитаты из первоисточников.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "statement": {
                                "type": "string",
                                "description": "Вопрос или утверждение для проверки по канону."
                            }
                        },
                        "required": ["statement"]
                    }
                },
                {
                    "name": "get_arknights_document",
                    "description": "Получить полный текст документа из базы по его external_id или фрагменту названия.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "id_or_title": {
                                "type": "string",
                                "description": "Идентификатор документа (например: 'prts_char_char_4133_logos', 'prts_terra_chronology_full', 'prts_faction_卡兹戴尔', 'story:obt/main/level_main_08-03_beg')"
                            }
                        },
                        "required": ["id_or_title"]
                    }
                },
                {
                    "name": "resolve_arknights_alias",
                    "description": "Справочник синонимов и имен: мгновенно находит русские, английские и китайские соответствия персонажей, фракций, врагов и событий.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Имя или кодовое название (например: 'Логос', 'Кощей', 'W', 'Амия', '逻各斯', 'Ishar-mla')"
                            }
                        },
                        "required": ["name"]
                    }
                },
                {
                    "name": "get_terra_timeline",
                    "description": "Получить хронологическую летопись Терры (泰拉年表) по году или ключевому событию (1030-1100 гг., падение Бабеля, Чернобог, Лондиниум).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "filter": {
                                "type": "string",
                                "description": "Год или название события (например: '1094', '1090', 'Бабель', 'Урсус', 'Babel')"
                            }
                        }
                    }
                },
                {
                    "name": "list_arknights_factions",
                    "description": "Список всех 32 государств, корпораций и тайных организаций Терры с русскими и китайскими названиями.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {}
                    }
                },
                {
                    "name": "get_lore_database_stats",
                    "description": "Получить статистику базы данных Arknights: количество документов, объем текста, разбивка по источникам, статус реранкера и словаря синонимов.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {}
                    }
                }
            ]
        }
    })
}

fn handle_tool_call(
    id: Value,
    params: Value,
    index: &mut Index,
    names: Option<&Names>,
    collection: &str,
) -> Value {
    let tool_name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));

    let result_text = match tool_name {
        "search_arknights_lore" => {
            let query = args.get("query").and_then(|q| q.as_str()).unwrap_or("");
            let k = args.get("k").and_then(|k| k.as_i64()).unwrap_or(5);
            tool_search(index, names, collection, query, k)
        }
        "get_story_scene" => {
            let stage = args.get("stage").and_then(|s| s.as_str()).unwrap_or("");
            let part = args.get("part").and_then(|p| p.as_str()).unwrap_or("all");
            let filter = args.get("filter").and_then(|f| f.as_str()).unwrap_or("");
            tool_get_story_scene(index, collection, stage, part, filter)
        }
        "verify_lore_fact" => {
            let statement = args.get("statement").and_then(|s| s.as_str()).unwrap_or("");
            tool_verify_lore_fact(index, names, collection, statement)
        }
        "get_arknights_document" => {
            let id_or_title = args.get("id_or_title").and_then(|i| i.as_str()).unwrap_or("");
            tool_get_document(index, collection, id_or_title)
        }
        "resolve_arknights_alias" => {
            let name = args.get("name").and_then(|n| n.as_str()).unwrap_or("");
            tool_resolve_alias(index, collection, name)
        }
        "get_terra_timeline" => {
            let filter = args.get("filter").and_then(|f| f.as_str()).unwrap_or("");
            tool_get_timeline(index, collection, filter)
        }
        "list_arknights_factions" => tool_list_factions(),
        "get_lore_database_stats" => tool_get_stats(index, names, collection),
        _ => {
            return json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "isError": true,
                    "content": [{
                        "type": "text",
                        "text": format!("Unknown tool: {tool_name}")
                    }]
                }
            });
        }
    };

    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{
                "type": "text",
                "text": result_text
            }]
        }
    })
}

fn tool_search(
    index: &mut Index,
    names: Option<&Names>,
    collection: &str,
    query: &str,
    k: i64,
) -> String {
    if query.trim().is_empty() {
        return "Ошибка: поисковый запрос пуст.".to_string();
    }

    // 1. Нормализация имени (русские/китайские имена -> канонические английские)
    let normalized = match names {
        Some(n) => n.normalize(query),
        None => query.to_string(),
    };

    // 2. Расширение запроса (добавление терминов досье, рас, параметров и мультихоп-графа)
    let expanded = expand_query(&normalized);

    // 3. Поиск (с реранкером, если он загружен в index)
    let hits = match index.search(collection, &expanded, k) {
        Ok(h) => h,
        Err(e) => return format!("Ошибка поиска: {e}"),
    };

    if hits.is_empty() {
        return format!("По запросу '{query}' ничего не найдено.");
    }

    let has_reranker = index.has_reranker();
    let rerank_badge = if has_reranker { " [Reranked via tl-boost]" } else { " [BM25]" };

    let mut out = format!(
        "Поисковый запрос: \"{query}\"\n(Каноническое расширение: \"{expanded}\"){rerank_badge}\nНайдено {} результатов:\n\n",
        hits.len()
    );

    for (i, h) in hits.iter().enumerate() {
        let snippet = h.text.trim();
        let canon_str = if h.canon { "CANON" } else { "FAN/THEORY" };
        out.push_str(&format!(
            "[{}] Score: {:.2} | [{canon_str}] {}\n{}\n{}\n\n",
            i + 1,
            h.score,
            h.title,
            "-".repeat(60),
            snippet
        ));
    }

    out
}

fn tool_get_story_scene(
    index: &Index,
    collection: &str,
    stage: &str,
    part: &str,
    filter: &str,
) -> String {
    let stage_trim = stage.trim().to_lowercase();
    if stage_trim.is_empty() {
        return "Ошибка: укажите код стадии (например 'R8-3' или '0-1').".to_string();
    }

    // Преобразуем формат типа "r8-3" в "08-03" или проверяем оба
    let normalized_stage = if stage_trim.starts_with('r') || stage_trim.starts_with('m') || stage_trim.starts_with('e') {
        stage_trim[1..].to_string()
    } else {
        stage_trim.clone()
    };

    let part_lower = part.trim().to_lowercase();
    let filter_lower = filter.trim().to_lowercase();

    let mut matched_docs = Vec::new();

    for d in index.store().documents(collection) {
        if !d.external_id.starts_with("story:") {
            continue;
        }

        let id_lower = d.external_id.to_lowercase();
        let title_lower = d.title.to_lowercase();

        let stage_matches = title_lower.contains(&stage_trim)
            || id_lower.contains(&stage_trim)
            || (!normalized_stage.is_empty() && (title_lower.contains(&normalized_stage) || id_lower.contains(&normalized_stage)));

        if !stage_matches {
            continue;
        }

        // Фильтр части (beg / end)
        if !part_lower.is_empty() && part_lower != "all" {
            if (part_lower == "beg" || part_lower == "before") && !id_lower.contains("beg") && !title_lower.contains("before") {
                continue;
            }
            if (part_lower == "end" || part_lower == "after") && !id_lower.contains("end") && !title_lower.contains("after") {
                continue;
            }
        }

        matched_docs.push(d);
    }

    if matched_docs.is_empty() {
        return format!("Сюжетная сцена для стадии '{stage}' не найдена в базе данных.");
    }

    // Предпочитаем английские тексты, если есть
    matched_docs.sort_by_key(|d| if d.lang == "en" { 0 } else { 1 });

    let mut out = String::new();
    let mut total_count = 0;

    for doc in matched_docs {
        out.push_str(&format!("# {}\n(ID: `{}` | Lang: {:?})\n\n", doc.title, doc.external_id, doc.lang));

        let cleaned = clean_arknights_script(&doc.body, &filter_lower);
        out.push_str(&cleaned);
        out.push_str("\n\n---\n\n");
        total_count += 1;
        if total_count >= 2 {
            break;
        }
    }

    out
}

fn clean_arknights_script(raw: &str, filter: &str) -> String {
    let mut lines_out = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // 1. Формат реплики: [name="Character"] Реплика
        if let Some(rest) = trimmed.strip_prefix("[name=\"") {
            if let Some(idx) = rest.find("\"]") {
                let name = &rest[..idx];
                let speech = rest[idx + 2..].trim();

                if !filter.is_empty() {
                    let fl = filter.to_lowercase();
                    if !name.to_lowercase().contains(&fl) && !speech.to_lowercase().contains(&fl) {
                        continue;
                    }
                }
                lines_out.push(format!("**{name}**: {speech}"));
                continue;
            }
        }

        // 2. Субтитры или важные текстовые подсказки
        if let Some(rest) = trimmed.strip_prefix("[Subtitle(text=\"") {
            if let Some(idx) = rest.find("\")]") {
                let text = &rest[..idx];
                if filter.is_empty() || text.to_lowercase().contains(filter) {
                    lines_out.push(format!("*[Субтитр]: {text}*"));
                }
                continue;
            }
        }

        // 3. Выборы в диалогах: [Decision(options="...")]
        if let Some(rest) = trimmed.strip_prefix("[Decision(options=\"") {
            if let Some(idx) = rest.find("\")]") {
                let opts = &rest[..idx];
                lines_out.push(format!("*[Выбор: {opts}]*"));
                continue;
            }
        }

        // 4. Пропускаем чисто служебные теги движка
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            continue;
        }

        // 5. Обычный повествовательный текст
        if filter.is_empty() || trimmed.to_lowercase().contains(filter) {
            lines_out.push(format!("> {trimmed}"));
        }
    }

    if lines_out.is_empty() {
        if !filter.is_empty() {
            format!("(Реплик с фильтром '{filter}' в сцене не найдено)")
        } else {
            "(Сцена не содержит текстовых диалогов)".to_string()
        }
    } else {
        lines_out.join("\n\n")
    }
}

fn tool_verify_lore_fact(
    index: &mut Index,
    names: Option<&Names>,
    collection: &str,
    statement: &str,
) -> String {
    if statement.trim().is_empty() {
        return "Ошибка: укажите утверждение или вопрос для проверки.".to_string();
    }

    let normalized = match names {
        Some(n) => n.normalize(statement),
        None => statement.to_string(),
    };
    let expanded = expand_query(&normalized);

    let hits = match index.search(collection, &expanded, 6) {
        Ok(h) => h,
        Err(e) => return format!("Ошибка проверки: {e}"),
    };

    if hits.is_empty() {
        return format!("По запросу '{statement}' подтверждающих фактов в каноне не найдено.");
    }

    let mut out = "# Проверка факта по лору Arknights\n\n".to_string();
    out.push_str(&format!("- **Вопрос / Утверждение:** {statement}\n"));
    out.push_str(&format!("- **Ключевые сущности:** {expanded}\n\n"));
    out.push_str("### Подтверждающие источники из канона:\n\n");

    for (i, h) in hits.iter().take(4).enumerate() {
        let canon = if h.canon { "КАНОН (Официально)" } else { "Фан/Теория" };
        out.push_str(&format!(
            "**[{}] {}** (Оценка релевантности: `{:.2}`)\n*Статус:* {}\n\n{}\n\n---\n\n",
            i + 1,
            h.title,
            h.score,
            canon,
            h.text.trim()
        ));
    }

    out
}

fn tool_get_document(index: &Index, collection: &str, id_or_title: &str) -> String {
    let lower = id_or_title.to_lowercase();
    let doc = index
        .store()
        .documents(collection)
        .find(|d| d.external_id.to_lowercase() == lower || d.title.to_lowercase().contains(&lower));

    match doc {
        Some(d) => format!(
            "ID: {}\nTitle: {}\nSource: {}\nLang: {:?}\nCanon: {}\n{}\n\n{}",
            d.external_id,
            d.title,
            d.source,
            d.lang,
            d.canon,
            "=".repeat(60),
            d.body
        ),
        None => {
            // Попробуем предложить похожие документы
            let suggestions: Vec<String> = index
                .store()
                .documents(collection)
                .filter(|d| d.title.to_lowercase().contains(&lower) || d.external_id.to_lowercase().contains(&lower))
                .take(5)
                .map(|d| format!("- `{}`: {}", d.external_id, d.title))
                .collect();

            if suggestions.is_empty() {
                format!("Документ '{id_or_title}' не найден в коллекции '{collection}'.")
            } else {
                format!(
                    "Документ '{id_or_title}' не найден. Возможно, вы имели в виду:\n\n{}",
                    suggestions.join("\n")
                )
            }
        }
    }
}

fn tool_resolve_alias(index: &Index, collection: &str, name: &str) -> String {
    let lower = name.trim().to_lowercase();
    let mut matches = Vec::new();

    for a in index.store().aliases_of(collection) {
        if a.alias.to_lowercase() == lower || a.canonical.to_lowercase() == lower {
            matches.push(a);
        }
    }

    if matches.is_empty() {
        // нестрогий поиск
        for a in index.store().aliases_of(collection) {
            if a.alias.to_lowercase().contains(&lower) || a.canonical.to_lowercase().contains(&lower) {
                matches.push(a);
                if matches.len() >= 10 {
                    break;
                }
            }
        }
    }

    if matches.is_empty() {
        return format!("Псевдоним или имя '{name}' не найдены в базе.");
    }

    let mut out = format!("Соответствия для '{name}':\n\n");
    for m in matches {
        out.push_str(&format!(
            "- Псевдоним: {}\n  Каноническое имя: {}\n  Тип: {}\n  Источник: {}\n\n",
            m.alias, m.canonical, m.kind, m.source
        ));
    }
    out
}

fn tool_get_timeline(index: &Index, collection: &str, filter: &str) -> String {
    let timeline_doc = index
        .store()
        .documents(collection)
        .find(|d| d.external_id == "prts_terra_chronology_full");

    let Some(doc) = timeline_doc else {
        return "Хронология Терры не найдена в хранилище.".to_string();
    };

    if filter.trim().is_empty() {
        return doc.body.chars().take(4000).collect::<String>() + "\n\n... (для конкретного года укажите параметр filter, например '1094')";
    }

    let f_lower = filter.trim().to_lowercase();
    let mut matching_blocks = Vec::new();
    let mut current_block = Vec::new();
    let mut matched = false;

    for line in doc.body.lines() {
        if line.starts_with("## ") {
            if matched && !current_block.is_empty() {
                matching_blocks.push(current_block.join("\n"));
            }
            current_block.clear();
            matched = line.to_lowercase().contains(&f_lower);
            current_block.push(line);
        } else {
            if line.to_lowercase().contains(&f_lower) {
                matched = true;
            }
            current_block.push(line);
        }
    }
    if matched && !current_block.is_empty() {
        matching_blocks.push(current_block.join("\n"));
    }

    if matching_blocks.is_empty() {
        format!("Событий по фильтру '{filter}' в хронологии не найдено.")
    } else {
        format!("Найдено в хронологии Терры по фильтру '{filter}':\n\n{}", matching_blocks.join("\n\n---\n\n"))
    }
}

fn tool_list_factions() -> String {
    let factions = [
        ("Каздель (Kazdel)", "卡兹戴尔", "prts_faction_卡兹戴尔"),
        ("Виктория (Victoria)", "维多利亚", "prts_faction_维多利亚"),
        ("Урсус (Ursus)", "乌萨斯", "prts_faction_乌萨斯"),
        ("Колумбия (Columbia)", "哥伦比亚", "prts_faction_哥伦比亚"),
        ("Янь (Yan)", "炎国", "prts_faction_炎国"),
        ("Лунмэнь (Lungmen)", "龙门", "prts_faction_龙门"),
        ("Латерано (Laterano)", "拉特兰", "prts_faction_拉特兰"),
        ("Лейтания (Leithanien)", "莱塔尼亚", "prts_faction_莱塔尼亚"),
        ("Сиракузы (Siracusa)", "叙拉古", "prts_faction_叙拉古"),
        ("Иберия (Iberia)", "伊比利亚", "prts_faction_伊比利亚"),
        ("Агор (Aegir)", "阿戈尔", "prts_faction_阿戈尔"),
        ("Саргон (Sargon)", "萨尔贡", "prts_faction_萨尔贡"),
        ("Кьераг (Kjerag)", "谢拉格", "prts_faction_谢拉格"),
        ("Казимеж (Kazimierz)", "卡西米尔", "prts_faction_卡西米尔"),
        ("Рим-Биллитон (Rim Billiton)", "雷姆必拓", "prts_faction_雷姆必拓"),
        ("Боливар (Bolívar)", "玻利瓦尔", "prts_faction_玻利瓦尔"),
        ("Минос (Minos)", "米诺斯", "prts_faction_米诺斯"),
        ("Сиеста (Siesta)", "汐斯塔", "prts_faction_汐斯塔"),
        ("Родос Айленд (Rhodes Island)", "罗德岛", "prts_faction_罗德岛"),
        ("Бабель (Babel)", "巴别塔", "prts_faction_巴别塔"),
        ("Реййн Лаб (Rhine Lab)", "莱茵生命", "prts_faction_莱茵生命"),
        ("Военная Комиссия Каздели", "萨卡兹军事委员会", "prts_faction_萨卡兹军事委员会"),
        ("Восстание Reunion", "整合运动", "prts_faction_整合运动"),
        ("Дублинн (Dublinn)", "深池", "prts_faction_深池"),
        ("Церковь Глубин (Church of the Deep)", "深海教会", "prts_faction_深海教会"),
        ("Блекстил (Blacksteel Worldwide)", "黑钢国际", "prts_faction_黑钢国际"),
        ("Фонд Мейландер (Maylander)", "梅兰德基金会", "prts_faction_梅兰德基金会"),
        ("Пингвин Логистикс", "企鹅物流", "prts_faction_企鹅物流"),
        ("Шаньхайчжун", "山海众", "prts_faction_山海众"),
        ("Багрово-алая труппа (Crimson Troupe)", "猩红剧团", "prts_faction_猩红剧团"),
        ("Ржавые Молоты (Rusthammers)", "锈锤", "prts_faction_锈锤"),
        ("Бланкавуд (Blancowood)", "蓝卡坞", "prts_faction_蓝卡坞"),
    ];

    let mut out = "Государства, фракции и организации Терры (32 фракции):\n\n".to_string();
    for (ru, cn, id) in factions {
        out.push_str(&format!("- **{ru}** ({cn}) — ID: `{id}`\n"));
    }
    out.push_str("\nДля просмотра полного досье вызовите `get_arknights_document(id)`.");
    out
}

fn tool_get_stats(index: &mut Index, names: Option<&Names>, collection: &str) -> String {
    let mut total_docs = 0;
    let mut total_chars = 0;
    let mut sources: BTreeMap<String, usize> = BTreeMap::new();

    for d in index.store().documents(collection) {
        total_docs += 1;
        total_chars += d.body.chars().count();
        *sources.entry(d.source.clone()).or_insert(0) += 1;
    }

    let has_reranker = index.has_reranker();
    let alias_count = names.map(|n| n.len()).unwrap_or(0);

    let mut out = format!(
        "База данных Arknights:\n- Всего документов: {}\n- Всего символов: {}\n- Поисковых чанков: {}\n- Ранжировщик (tl-boost Reranker): {}\n- Загружено синонимов/псевдонимов: {}\n\nРазбивка по источникам:\n",
        total_docs,
        total_chars,
        index.collection(collection).n_chunks(),
        if has_reranker { "Активен (LambdaRank v7)" } else { "Выключен" },
        alias_count
    );

    for (s, count) in sources {
        out.push_str(&format!("  - {s:<25}: {count:>5} документов\n"));
    }
    out
}

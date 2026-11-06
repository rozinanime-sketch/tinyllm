//! tl-web: веб-интерфейс tinyllm. Отдаёт страницу (`crates/tl-web-ui/dist`, собирается trunk)
//! и API для неё. Чат общий для всех открытых окон: события идут через Server-Sent Events.
//!
//!   cargo run --release -p tl-web -- [--addr 127.0.0.1:3030] [--model data/models/sft/best.tlm]

mod runs;
mod worker;

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Path as UrlPath, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream, StreamExt};
use tl_web_api::*;
use tokio::sync::{broadcast, oneshot};
use tokio_stream::wrappers::BroadcastStream;
use tower_http::services::{ServeDir, ServeFile};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use worker::{Chat, Job};

pub const COLLECTION: &str = "arknights";
pub const TOKENIZER_PATH: &str = "data/models/arknights-ru-4k.bpe";
const MODELS_DIR: &str = "data/models";
const UI_DIR: &str = "crates/tl-web-ui/dist";
const DEFAULT_STORE: &str = "data/store";

struct App {
    chat: Arc<Chat>,
    jobs: Mutex<mpsc::Sender<Job>>,
    next_id: AtomicU64,
    /// Хранилище документов и индекс поиска: общие для чата и вкладки «Данные».
    index: Arc<Mutex<tl_rag::Index>>,
    swarm: Arc<tl_rag::SwarmManager>,
}

type Shared = State<Arc<App>>;
type ApiError = (StatusCode, String);

fn fail(e: impl std::fmt::Display) -> ApiError {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

fn bad_request(e: impl std::fmt::Display) -> ApiError {
    (StatusCode::BAD_REQUEST, e.to_string())
}

/// Блокирующая работа (поиск, файлы, модель) вне потоков tokio.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<Json<T>, ApiError> {
    tokio::task::spawn_blocking(f).await.map_err(fail)?.map(Json).map_err(fail)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let addr = flag("--addr").unwrap_or_else(|| "127.0.0.1:3030".into());
    let store = std::env::var("TL_STORE").unwrap_or_else(|_| DEFAULT_STORE.into());
    let mut index = match tl_rag::Index::open(&store) {
        Ok(ix) => ix,
        Err(e) => {
            eprintln!("store {store}: {e}");
            std::process::exit(1);
        }
    };
    index.set_reranker(tl_rag::rerank::load_default());
    let t0 = std::time::Instant::now();
    let c = index.collection(COLLECTION);
    eprintln!("index: {} documents, {} chunks in {:.1}s", c.n_docs(), c.n_chunks(), t0.elapsed().as_secs_f32());
    let index = Arc::new(Mutex::new(index));
    let model = flag("--model").or_else(|| {
        [
            "data/models/amiya-1.5b-q4.tlm",
            "data/models/molab/base-sft-best-q8.tlm",
            "data/models/base-sft-q4.tlm",
            "data/models/molab/base-sft-best-q4.tlm",
            "data/models/sft/best-q4.tlm",
            "data/models/sft/best.tlm",
            "data/models/small/best.tlm",
        ]
        .iter()
        .find(|p| Path::new(p).exists())
        .map(|p| p.to_string())
    });

    let (events, _) = broadcast::channel(4096);
    let (chat, max_id) = Chat::new_with_storage(
        events,
        Some(std::path::PathBuf::from("data/store/chat_history.jsonl")),
        worker::MAX_CHAT_HISTORY,
    );
    let chat = Arc::new(chat);
    let (jobs_tx, jobs_rx) = mpsc::channel();
    {
        let (chat, index) = (chat.clone(), index.clone());
        std::thread::spawn(move || worker::run(chat, jobs_rx, index, model));
    }
    let swarm = Arc::new(tl_rag::SwarmManager::new("local-node", "Alex-Laptop", &addr, "amiya-1.5b-q4", 13.8));
    swarm.start_lan_discovery(3039);
    let app = Arc::new(App { chat, jobs: Mutex::new(jobs_tx), next_id: AtomicU64::new(max_id + 1), index, swarm });

    if !Path::new(UI_DIR).join("index.html").exists() {
        eprintln!("note: {UI_DIR} is missing — build the page with `trunk build --release` in crates/tl-web-ui");
    }
    let ui = ServeDir::new(UI_DIR).fallback(ServeFile::new(Path::new(UI_DIR).join("index.html")));
    let router = Router::new()
        .route("/api/chat/events", get(chat_events))
        .route("/api/chat/ask", post(chat_ask))
        .route("/api/chat/clear", post(chat_clear))
        .route("/api/chat/cancel/{id}", post(chat_cancel))
        .route("/api/chat/stats", get(chat_stats))
        .route("/api/runs", get(list_runs))
        .route("/api/runs/{name}/points", get(run_points))
        .route("/api/runs/{name}/log", get(run_log))
        .route("/api/runs/{name}/log/stream", get(run_log_stream))
        .route("/api/models", get(list_models))
        .route("/api/models/select", post(select_model))
        .route("/api/models/eval", post(eval_model))
        .route("/api/data/stats", get(data_stats))
        .route("/api/data/search", get(data_search))
        .route("/api/data/aliases", get(data_aliases))
        .route("/api/swarm/peers", get(swarm_peers))
        .route("/api/swarm/ping", post(swarm_ping))
        .route("/api/agent/sysinfo", get(agent_sysinfo))
        .route("/api/agent/ps", get(agent_ps))
        .nest_service("/avatars", ServeDir::new("data/avatars"))
        .nest_service("/lore-images", ServeDir::new("data/lore_images"))
        .fallback_service(ui)
        .with_state(app);

    use axum::serve::ListenerExt;
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("cannot listen on {addr}: {e}"))
        .tap_io(|tcp_stream| {
            let _ = tcp_stream.set_nodelay(true);
        });
    eprintln!("tinyllm web: http://{addr} (TCP_NODELAY active)");
    axum::serve(listener, router).await.expect("server error");
}

// ---------------------------------------------------------------------------
// чат
// ---------------------------------------------------------------------------

fn sse_json<T: serde::Serialize>(v: &T) -> Event {
    Event::default().data(serde_json::to_string(v).unwrap_or_default())
}

/// Сначала вся история, затем живые события. Если окно отстало (переполнился буфер
/// событий), ему заново отправляется вся история — так окна не расходятся.
async fn chat_events(State(app): Shared) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = app.chat.events.subscribe(); // подписываемся до снимка, чтобы не потерять события
    let snapshot = ChatEvent::Snapshot(app.chat.history.lock().unwrap().clone());
    let chat = app.chat.clone();
    let live = BroadcastStream::new(rx).map(move |ev| {
        let ev = ev.unwrap_or_else(|_lagged| ChatEvent::Snapshot(chat.history.lock().unwrap().clone()));
        Ok(sse_json(&ev))
    });
    Sse::new(stream::once(async move { Ok(sse_json(&snapshot)) }).chain(live)).keep_alive(KeepAlive::default())
}

async fn chat_ask(State(app): Shared, Json(req): Json<AskRequest>) -> Result<Json<u64>, ApiError> {
    let question = req.question.trim().to_string();
    if question.is_empty() || question.chars().count() > 500 {
        return Err(bad_request("question must be 1..500 characters"));
    }
    let id = app.next_id.fetch_add(1, Ordering::Relaxed);
    let msg = ChatMessage {
        id,
        question,
        normalized: String::new(),
        answer: String::new(),
        sources: Vec::new(),
        prompt: String::new(),
        model: String::new(),
        done: false,
        error: None,
        graph_relations: Vec::new(),
    };
    app.chat.push(msg.clone());
    let _ = app.chat.events.send(ChatEvent::Asked(msg));
    app.jobs.lock().unwrap().send(Job::Ask { id }).map_err(fail)?;
    Ok(Json(id))
}

async fn chat_clear(State(app): Shared) -> Json<()> {
    let _ = app.jobs.lock().unwrap().send(Job::CancelAll);
    app.chat.clear();
    let _ = app.chat.events.send(ChatEvent::Cleared);
    let _ = app.chat.events.send(ChatEvent::Snapshot(Vec::new()));
    Json(())
}

async fn chat_cancel(State(app): Shared, UrlPath(id): UrlPath<u64>) -> Json<()> {
    let _ = app.jobs.lock().unwrap().send(Job::Cancel { id });
    Json(())
}

#[derive(serde::Serialize)]
struct ServerChatStats {
    active_requests: usize,
    total_tokens: u64,
    model: Option<String>,
}

async fn chat_stats(State(app): Shared) -> Json<ServerChatStats> {
    Json(ServerChatStats {
        active_requests: app.chat.active_count.load(Ordering::Relaxed),
        total_tokens: app.chat.total_tokens.load(Ordering::Relaxed),
        model: app.chat.model_path.lock().unwrap().clone(),
    })
}

// ---------------------------------------------------------------------------
// обучение
// ---------------------------------------------------------------------------

fn checked_run(name: &str) -> Result<(), ApiError> {
    if runs::valid_name(name) {
        Ok(())
    } else {
        Err(bad_request("bad run name"))
    }
}

async fn list_runs() -> Result<Json<Vec<Run>>, ApiError> {
    blocking(|| Ok(runs::list(Path::new(MODELS_DIR)))).await
}

async fn run_points(UrlPath(name): UrlPath<String>) -> Result<Json<Vec<Point>>, ApiError> {
    checked_run(&name)?;
    blocking(move || {
        let csv = std::fs::read_to_string(Path::new(MODELS_DIR).join(&name).join("log.csv")).map_err(|e| e.to_string())?;
        Ok(runs::points(&csv))
    })
    .await
}

async fn run_log(UrlPath(name): UrlPath<String>, Query(q): Query<HashMap<String, String>>) -> Result<Json<Vec<String>>, ApiError> {
    checked_run(&name)?;
    let n = q.get("tail").and_then(|v| v.parse().ok()).unwrap_or(200usize).min(5000);
    blocking(move || Ok(runs::tail(&runs::text_log(Path::new(MODELS_DIR), &name), n))).await
}

/// Новые строки текстового лога раз в секунду (с текущего конца файла).
async fn run_log_stream(UrlPath(name): UrlPath<String>) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    checked_run(&name)?;
    let path: PathBuf = runs::text_log(Path::new(MODELS_DIR), &name);
    let start = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let lines = stream::unfold((path, start), |(path, pos)| async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let p = path.clone();
            let (lines, next) = tokio::task::spawn_blocking(move || runs::read_new_lines(&p, pos)).await.unwrap_or((Vec::new(), pos));
            if !lines.is_empty() {
                return Some((Ok(sse_json(&lines)), (path, next)));
            }
        }
    });
    Ok(Sse::new(lines).keep_alive(KeepAlive::default()))
}

// ---------------------------------------------------------------------------
// модели
// ---------------------------------------------------------------------------

fn find_checkpoints(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            find_checkpoints(&p, out);
        } else if p.extension().is_some_and(|x| x == "tlm") {
            out.push(p);
        }
    }
}

/// Путь чекпоинта из запроса: только файлы .tlm внутри каталога моделей.
fn checked_model(path: &str) -> Result<(), ApiError> {
    let p = Path::new(path);
    let inside = p.starts_with(MODELS_DIR) && !p.components().any(|c| matches!(c, std::path::Component::ParentDir));
    if inside && p.extension().is_some_and(|x| x == "tlm") && p.exists() {
        Ok(())
    } else {
        Err(bad_request("unknown model"))
    }
}

async fn list_models(State(app): Shared) -> Result<Json<Vec<ModelInfo>>, ApiError> {
    let active = app.chat.model_path.lock().unwrap().clone();
    blocking(move || {
        let mut paths = Vec::new();
        find_checkpoints(Path::new(MODELS_DIR), &mut paths);
        paths.sort();
        Ok(paths
            .iter()
            .filter_map(|p| {
                let cfg = tl_model::Model::read_config(p).ok()?;
                let path = p.display().to_string();
                Some(ModelInfo {
                    params: cfg.num_params(),
                    d_model: cfg.d_model,
                    n_layers: cfg.n_layers,
                    n_heads: cfg.n_heads,
                    context: cfg.max_seq_len,
                    vocab: cfg.vocab_size,
                    size_mb: std::fs::metadata(p).map(|m| m.len() as f32 / 1e6).unwrap_or(0.0),
                    active: active.as_deref() == Some(path.as_str()),
                    path,
                })
            })
            .collect())
    })
    .await
}

async fn select_model(State(app): Shared, Json(req): Json<SelectModel>) -> Result<Json<()>, ApiError> {
    checked_model(&req.path)?;
    let (reply, done) = oneshot::channel();
    app.jobs.lock().unwrap().send(Job::SetModel { path: req.path, reply }).map_err(fail)?;
    done.await.map_err(fail)?.map_err(bad_request)?;
    Ok(Json(()))
}

/// Метрики eval-qa на 100 вопросах. Модель загружается в отдельном потоке, чат не ждёт.
async fn eval_model(Json(req): Json<SelectModel>) -> Result<Json<QaReport>, ApiError> {
    checked_model(&req.path)?;
    blocking(move || {
        let model = tl_model::Model::load(&req.path).map_err(|e| e.to_string())?;
        let tok = tl_tokenizer::Tokenizer::load(TOKENIZER_PATH)?;
        if model.cfg.vocab_size != tok.vocab_size() {
            return Err("model and tokenizer vocab sizes differ".into());
        }
        let examples = tl_train::load_jsonl("data/sft/eval.jsonl").map_err(|e| e.to_string())?;
        let m = tl_train::eval_qa(&model, &tok, &examples, 100, 10);
        Ok(QaReport {
            path: req.path,
            total: m.total,
            exact: m.exact,
            positives: m.positives,
            cited_right: m.cited_right,
            negatives: m.negatives,
            refused_right: m.refused_right,
            by_kind: m.by_kind.into_iter().map(|(k, (ok, n))| (k, ok, n)).collect(),
            mistakes: m.mistakes,
        })
    })
    .await
}

// ---------------------------------------------------------------------------
// данные
// ---------------------------------------------------------------------------

async fn data_stats(State(app): Shared) -> Result<Json<Vec<CollectionStats>>, ApiError> {
    let index = app.index.clone();
    blocking(move || {
        let stats = index.lock().unwrap().store().stats();
        Ok(stats
            .into_iter()
            .map(|s| CollectionStats { collection: s.collection, source: s.source, documents: s.documents, chars: s.chars })
            .collect())
    })
    .await
}

async fn data_search(State(app): Shared, Query(q): Query<HashMap<String, String>>) -> Result<Json<Vec<SearchHit>>, ApiError> {
    let query = q.get("q").cloned().unwrap_or_default();
    if query.trim().is_empty() {
        return Ok(Json(Vec::new()));
    }
    let index = app.index.clone();
    blocking(move || {
        let mut index = index.lock().unwrap();
        let normalized = index.names(COLLECTION).map_err(|e| e.to_string())?.normalize(&query);
        let hits = index.search(COLLECTION, &tl_rag::expand_query(&normalized), 20).map_err(|e| e.to_string())?;
        Ok(hits.into_iter().map(|h| SearchHit { title: h.title, text: h.text, score: h.score, canon: h.canon }).collect())
    })
    .await
}

async fn data_aliases(State(app): Shared, Query(q): Query<HashMap<String, String>>) -> Result<Json<Vec<Alias>>, ApiError> {
    let filter = q.get("q").cloned().unwrap_or_default();
    let index = app.index.clone();
    blocking(move || {
        let rows = index.lock().unwrap().store().aliases(COLLECTION, &filter, 300);
        Ok(rows.into_iter().map(|(alias, canonical, kind, verified)| Alias { alias, canonical, kind, verified }).collect())
    })
    .await
}

// ---------------------------------------------------------------------------
// P2P Swarm & Системный агент
// ---------------------------------------------------------------------------

async fn swarm_peers(State(app): Shared) -> Json<Vec<tl_rag::NodePeer>> {
    Json(app.swarm.list_active_peers(60))
}

#[derive(serde::Deserialize)]
struct PeerPingReq {
    id: String,
    name: String,
    endpoint: String,
    model: String,
    tok_per_sec: f32,
    active_requests: usize,
}

async fn swarm_ping(State(app): Shared, Json(req): Json<PeerPingReq>) -> Json<serde_json::Value> {
    app.swarm.register_peer(tl_rag::NodePeer {
        id: req.id,
        name: req.name,
        endpoint: req.endpoint,
        model: req.model,
        tok_per_sec: req.tok_per_sec,
        active_requests: req.active_requests,
        last_seen_epoch_sec: 0,
    });
    Json(serde_json::json!({"status": "ok", "registered": true}))
}

async fn agent_sysinfo() -> Json<serde_json::Value> {
    let res = tl_rag::SystemTool::SysInfo.execute();
    Json(serde_json::json!({
        "success": res.success,
        "tool": res.tool_name,
        "output": res.output,
    }))
}

async fn agent_ps() -> Json<serde_json::Value> {
    let res = tl_rag::SystemTool::Processes.execute();
    Json(serde_json::json!({
        "success": res.success,
        "tool": res.tool_name,
        "output": res.output,
    }))
}

//! Общий чат: все открытые окна получают одни и те же события с сервера,
//! поэтому вопрос, заданный в одном окне, и ответ на него видны во всех.

use futures::StreamExt;
use leptos::prelude::*;
use leptos::task::spawn_local;
use tl_web_api::{AskRequest, ChatEvent, ChatMessage, ModelInfo};

use crate::api;

/// Применяет событие сервера к локальной копии истории.
fn apply(messages: &mut Vec<ChatMessage>, ev: ChatEvent) {
    match ev {
        ChatEvent::Snapshot(all) => *messages = all,
        ChatEvent::Asked(m) => {
            if !messages.iter().any(|x| x.id == m.id) {
                messages.push(m);
            }
        }
        ChatEvent::Sources { id, normalized, sources, prompt, graph_relations } => {
            if let Some(m) = messages.iter_mut().find(|m| m.id == id) {
                m.normalized = normalized;
                m.sources = sources;
                m.prompt = prompt;
                m.graph_relations = graph_relations;
            }
        }
        ChatEvent::Token { id, text } => {
            if let Some(m) = messages.iter_mut().find(|m| m.id == id) {
                m.answer.push_str(&text);
            }
        }
        ChatEvent::Done(done) => match messages.iter_mut().find(|m| m.id == done.id) {
            Some(m) => *m = done,
            None => messages.push(done),
        },
        ChatEvent::Cleared => messages.retain(|m| !m.done),
    }
}

/// Текст ответа, где ссылки [n] ведут к источникам этого сообщения.
fn answer_with_links(id: u64, text: &str) -> impl IntoView {
    let mut parts = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let Some(len) = rest[open..].find(']') else { break };
        let inner = &rest[open + 1..open + len];
        if inner.parse::<usize>().is_ok() {
            parts.push(view! { <span>{rest[..open].to_string()}</span> }.into_any());
            let href = format!("#src-{id}-{inner}");
            parts.push(view! { <a class="cite" href=href>{format!("[{inner}]")}</a> }.into_any());
        } else {
            parts.push(view! { <span>{rest[..open + len + 1].to_string()}</span> }.into_any());
        }
        rest = &rest[open + len + 1..];
    }
    parts.push(view! { <span>{rest.to_string()}</span> }.into_any());
    parts
}

fn message(m: ChatMessage) -> impl IntoView {
    let id = m.id;
    let rewritten = (!m.normalized.is_empty() && m.normalized != m.question).then(|| m.normalized.clone());
    let status = match (&m.error, m.done) {
        (Some(e), _) => view! { <div class="error">{format!("Ошибка: {e}")}</div> }.into_any(),
        (None, false) if m.answer.is_empty() => view! { <div class="muted">"ищу источники и думаю…"</div> }.into_any(),
        (None, false) => view! { <div class="muted">"печатает…"</div> }.into_any(),
        (None, true) => ().into_any(),
    };
    let sources = m
        .sources
        .iter()
        .map(|s| {
            let anchor = format!("src-{id}-{}", s.n);
            let kind = if s.canon { "" } else { " · фанатское" };
            view! {
                <details class="source" id=anchor>
                    <summary>{format!("[{}] {}{kind}", s.n, s.title)}</summary>
                    <pre>{s.text.clone()}</pre>
                </details>
            }
        })
        .collect_view();
    let prompt = (!m.prompt.is_empty()).then(|| {
        view! {
            <details class="prompt">
                <summary>"промпт модели"</summary>
                <pre>{m.prompt.clone()}</pre>
            </details>
        }
    });
    let graph_view = (!m.graph_relations.is_empty()).then(|| {
        let items = m.graph_relations.iter().map(|rel| {
            let parts: Vec<&str> = rel.split(" -> ").collect();
            let nodes = parts.iter().enumerate().map(|(idx, &p)| {
                let is_last = idx == parts.len() - 1;
                let badge_class = if idx == 0 { "graph-node entity" } else if is_last { "graph-node target" } else { "graph-node rel" };
                view! {
                    <span class=badge_class>{p.to_string()}</span>
                    {(!is_last).then(|| view! { <span class="graph-arrow">" ➔ "</span> })}
                }
            }).collect_view();
            view! {
                <div class="graph-path">{nodes}</div>
            }
        }).collect_view();
        view! {
            <div class="graph-relations">
                <div class="graph-header">"🔗 Граф знаний лора"</div>
                {items}
            </div>
        }
    });
    view! {
        <article class="message">
            <div class="user-row">
                <div class="user-avatar-badge" title="Доктор">"👨‍⚕️"</div>
                <div class="question">{m.question.clone()}</div>
            </div>
            {rewritten.map(|q| view! { <div class="muted small" style="margin-left: 42px;">{format!("понято как: {q}")}</div> })}
            <div class="assistant-row">
                <img class="assistant-avatar" src="/avatars/Amiya.png" alt="Amiya" title="Амия · Rhodes Island" />
                <div class="answer-wrapper">
                    <div class="assistant-name">"Амия · Rhodes Island"</div>
                    <div class="answer">{answer_with_links(id, &m.answer)}</div>
                </div>
            </div>
            {status}
            {graph_view}
            <div class="sources">{sources}</div>
            {prompt}
            {(!m.model.is_empty()).then(|| view! { <div class="muted small">{format!("модель: {}", m.model)}</div> })}
        </article>
    }
}

/// Вопросы тех видов, которым модель обучена отвечать (поля досье, сцены, реплики).
const EXAMPLES: &[&str] = &[
    "Какая раса у Амии?",
    "Какой рост у Кальцит?",
    "Откуда родом Техас?",
    "К какому классу относится Экзусиай?",
    "When is Lappland's birthday?",
    "What happens in 0-1 Collapse (Before Operation)?",
];

fn help(ask: impl Fn(String) + Copy + 'static) -> impl IntoView {
    view! {
        <div class="help">
            <p>
                "Это помощник по лору Arknights. Он ищет ответ в текстах игры (сюжет и досье оперативников) "
                "и отвечает со ссылками на источники [1], [2], [3]. Поболтать с ним не получится: "
                "спрашивайте о персонажах, местах и сценах. Имена можно писать по-русски."
            </p>
            <p class="muted">"Лучше всего модель понимает такие вопросы — нажмите, чтобы спросить:"</p>
            <div class="examples">
                {EXAMPLES.iter().map(|q| view! {
                    <button class="secondary" on:click=move |_| ask(q.to_string())>{*q}</button>
                }).collect_view()}
            </div>
        </div>
    }
}

#[component]
pub fn Chat() -> impl IntoView {
    let messages = RwSignal::new(Vec::<ChatMessage>::new());
    let connected = RwSignal::new(false);
    let input = RwSignal::new(String::new());
    let send_error = RwSignal::new(None::<String>);
    let active_model = RwSignal::new(None::<String>);

    // какая модель сейчас отвечает (обновляется раз в 30 секунд — её могли сменить в другом окне)
    let load_model = move || {
        spawn_local(async move {
            if let Ok(models) = api::get::<Vec<ModelInfo>>("/api/models").await {
                active_model.set(models.into_iter().find(|m| m.active).map(|m| m.path));
            }
        });
    };
    load_model();
    if let Ok(handle) = set_interval_with_handle(load_model, std::time::Duration::from_secs(30)) {
        on_cleanup(move || handle.clear());
    }

    // поток событий живёт, пока открыта страница
    spawn_local(async move {
        match api::events::<ChatEvent>("/api/chat/events") {
            Ok(stream) => {
                let mut stream = Box::pin(stream);
                while let Some(ev) = stream.next().await {
                    connected.set(true);
                    messages.update(|ms| apply(ms, ev));
                }
            }
            Err(e) => send_error.set(Some(e)),
        }
    });

    let send = move |question: String| {
        spawn_local(async move {
            let r: Result<u64, String> = api::post("/api/chat/ask", &AskRequest { question }).await;
            send_error.set(r.err());
        });
    };
    let ask = move || {
        let question = input.get_untracked().trim().to_string();
        if !question.is_empty() {
            input.set(String::new());
            send(question);
        }
    };
    let clear = move |_| {
        spawn_local(async move {
            let _: Result<(), String> = api::post("/api/chat/clear", &()).await;
        });
    };

    view! {
        <section class="chat">
            <div class="toolbar">
                <span class=move || if connected.get() { "dot ok" } else { "dot" }></span>
                <span class="muted">{move || if connected.get() { "чат общий для всех открытых окон" } else { "подключаюсь…" }}</span>
                <button class="secondary" on:click=clear>"Очистить"</button>
            </div>
            {move || match active_model.get() {
                None => view! { <div class="warning">"Модель не выбрана: выберите её на вкладке «Модели»."</div> }.into_any(),
                // дообученные отвечать модели лежат в data/models/sft*
                Some(path) if !path.contains("/sft") => view! {
                    <div class="warning">
                        {format!("Сейчас отвечает {path} — модель без дообучения (SFT). ")}
                        "Она умеет только продолжать текст в стиле игры, поэтому ответы будут бессмысленными. "
                        "После SFT выберите дообученную модель на вкладке «Модели»."
                    </div>
                }.into_any(),
                Some(path) => view! { <div class="muted small">{format!("отвечает: {path}")}</div> }.into_any(),
            }}
            <div class="messages">
                {move || {
                    let ms = messages.get();
                    if ms.is_empty() {
                        help(send).into_any()
                    } else {
                        ms.into_iter().map(message).collect_view().into_any()
                    }
                }}
            </div>
            <form class="ask" on:submit=move |ev: leptos::ev::SubmitEvent| {
                ev.prevent_default();
                ask();
            }>
                <textarea
                    rows="2"
                    placeholder="Вопрос… (Enter — отправить, Shift+Enter — новая строка)"
                    prop:value=move || input.get()
                    on:input=move |ev| input.set(event_target_value(&ev))
                    on:keydown=move |ev: leptos::ev::KeyboardEvent| {
                        if ev.key() == "Enter" && !ev.shift_key() {
                            ev.prevent_default();
                            ask();
                        }
                    }
                ></textarea>
                <button type="submit">"Спросить"</button>
            </form>
            {move || send_error.get().map(|e| view! { <div class="error">{e}</div> })}
            {move || (!messages.get().is_empty()).then(|| view! {
                <details class="more-examples"><summary>"примеры вопросов"</summary>{help(send)}</details>
            })}
        </section>
    }
}

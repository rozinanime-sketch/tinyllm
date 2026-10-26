//! Модели: чекпоинты, выбор модели для чата, оценка на вопросах из eval.

use leptos::prelude::*;
use leptos::task::spawn_local;
use tl_web_api::{ModelInfo, QaReport, SelectModel};

use crate::api;

fn pct(a: usize, b: usize) -> String {
    format!("{:.0}%", 100.0 * a as f32 / b.max(1) as f32)
}

fn report(r: QaReport) -> impl IntoView {
    let kinds = r.by_kind.iter().map(|(k, ok, n)| format!("{k}: {}", pct(*ok, *n))).collect::<Vec<_>>().join(" · ");
    let mistakes = r
        .mistakes
        .into_iter()
        .map(|(q, want, got)| {
            view! {
                <li>
                    <div>{q}</div>
                    <div class="small">"ожидалось: "<b>{want}</b></div>
                    <div class="small">"получилось: "<b>{got}</b></div>
                </li>
            }
        })
        .collect_view();
    view! {
        <div class="report">
            <h3>{format!("Оценка {}", r.path)}</h3>
            <p>
                {format!("точный ответ: {} из {} ({})", r.exact, r.total, pct(r.exact, r.total))}<br/>
                {format!("правильный источник: {}", pct(r.cited_right, r.positives))}<br/>
                {format!("честное «нет ответа»: {}", pct(r.refused_right, r.negatives))}
            </p>
            <p class="small">{kinds}</p>
            <details><summary>"примеры ошибок"</summary><ul>{mistakes}</ul></details>
        </div>
    }
}

#[component]
pub fn Models() -> impl IntoView {
    let models = RwSignal::new(Vec::<ModelInfo>::new());
    let busy = RwSignal::new(None::<String>);
    let error = RwSignal::new(None::<String>);
    let last_report = RwSignal::new(None::<QaReport>);

    let reload = move || {
        spawn_local(async move {
            match api::get::<Vec<ModelInfo>>("/api/models").await {
                Ok(m) => models.set(m),
                Err(e) => error.set(Some(e)),
            }
        });
    };
    reload();

    let select = move |path: String| {
        busy.set(Some(format!("загружаю {path}…")));
        spawn_local(async move {
            let r: Result<(), String> = api::post("/api/models/select", &SelectModel { path }).await;
            busy.set(None);
            error.set(r.err());
            reload();
        });
    };
    let evaluate = move |path: String| {
        busy.set(Some(format!("оцениваю {path} на 100 вопросах… (около минуты)")));
        spawn_local(async move {
            match api::post::<_, QaReport>("/api/models/eval", &SelectModel { path }).await {
                Ok(r) => last_report.set(Some(r)),
                Err(e) => error.set(Some(e)),
            }
            busy.set(None);
        });
    };

    view! {
        <section class="models">
            <table>
                <thead><tr>
                    <th>"чекпоинт"</th><th>"параметры"</th><th>"D × слоёв × голов"</th><th>"контекст"</th><th>"МБ"</th><th></th>
                </tr></thead>
                <tbody>
                    {move || models.get().into_iter().map(|m| {
                        let (p1, p2) = (m.path.clone(), m.path.clone());
                        view! {
                            <tr class:active=m.active>
                                <td>{m.path.clone()}{m.active.then_some(" ← в чате")}</td>
                                <td>{format!("{:.2}M", m.params as f32 / 1e6)}</td>
                                <td>{format!("{} × {} × {}", m.d_model, m.n_layers, m.n_heads)}</td>
                                <td>{m.context}</td>
                                <td>{format!("{:.1}", m.size_mb)}</td>
                                <td>
                                    <button class="secondary" disabled=m.active on:click=move |_| select(p1.clone())>"в чат"</button>
                                    <button class="secondary" on:click=move |_| evaluate(p2.clone())>"оценить"</button>
                                </td>
                            </tr>
                        }
                    }).collect_view()}
                </tbody>
            </table>
            {move || busy.get().map(|b| view! { <p class="muted">{b}</p> })}
            {move || error.get().map(|e| view! { <div class="error">{e}</div> })}
            {move || last_report.get().map(report)}
        </section>
    }
}

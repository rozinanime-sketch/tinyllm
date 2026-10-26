//! Обучение: список запусков, график loss и val loss, живой лог.

use std::time::Duration;

use futures::StreamExt;
use leptos::prelude::*;
use leptos::task::spawn_local;
use tl_web_api::{Point, Run};

use crate::api;

const W: f32 = 720.0;
const H: f32 = 260.0;
const PAD: f32 = 40.0;

/// График в SVG: train loss линией, val loss точками с линией.
fn chart(points: &[Point]) -> impl IntoView {
    let train: Vec<(usize, f32)> = points.iter().filter_map(|p| p.train_loss.map(|l| (p.step, l))).collect();
    let val: Vec<(usize, f32)> = points.iter().filter_map(|p| p.val_loss.map(|l| (p.step, l))).collect();
    if train.is_empty() && val.is_empty() {
        return view! { <p class="muted">"Пока нет точек."</p> }.into_any();
    }
    let all = train.iter().chain(&val);
    let max_step = all.clone().map(|p| p.0).max().unwrap_or(1).max(1) as f32;
    let (lo, hi) = all.fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.1), hi.max(p.1)));
    let (lo, hi) = (lo.floor(), hi.ceil().max(lo.floor() + 1.0));
    let x = move |s: usize| PAD + (W - 2.0 * PAD) * s as f32 / max_step;
    let y = move |l: f32| H - PAD - (H - 2.0 * PAD) * (l - lo) / (hi - lo);
    let line = |pts: &[(usize, f32)]| pts.iter().map(|&(s, l)| format!("{:.1},{:.1}", x(s), y(l))).collect::<Vec<_>>().join(" ");
    let dots = val.iter().map(|&(s, l)| view! { <circle cx=x(s) cy=y(l) r="3.5" class="val"/> }).collect_view();
    let grid = (0..=4)
        .map(|i| {
            let l = lo + (hi - lo) * i as f32 / 4.0;
            view! {
                <line x1=PAD x2=W - PAD y1=y(l) y2=y(l) class="grid"/>
                <text x="4" y=y(l) + 4.0 class="axis">{format!("{l:.1}")}</text>
            }
        })
        .collect_view();
    view! {
        <svg class="chart" viewBox=format!("0 0 {W} {H}")>
            {grid}
            <polyline points=line(&train) class="train"/>
            <polyline points=line(&val) class="val"/>
            {dots}
            <text x=W - PAD y=H - 8.0 class="axis" text-anchor="end">{format!("шаг {}", max_step as usize)}</text>
        </svg>
        <div class="legend"><span class="train">"— train loss"</span><span class="val">"● val loss"</span></div>
    }
    .into_any()
}

#[component]
pub fn Training() -> impl IntoView {
    let runs = RwSignal::new(Vec::<Run>::new());
    let selected = RwSignal::new(None::<String>);
    let points = RwSignal::new(Vec::<Point>::new());
    let log = RwSignal::new(Vec::<String>::new());
    let error = RwSignal::new(None::<String>);
    // номер текущей подписки на лог: старая подписка завершается, когда выбран другой запуск
    let generation = StoredValue::new(0u64);

    let load_runs = move || {
        spawn_local(async move {
            match api::get::<Vec<Run>>("/api/runs").await {
                Ok(r) => {
                    if selected.get_untracked().is_none() {
                        selected.set(r.first().map(|r| r.name.clone()));
                    }
                    runs.set(r);
                }
                Err(e) => error.set(Some(e)),
            }
        });
    };
    let load_points = move |name: String| {
        spawn_local(async move {
            if let Ok(p) = api::get::<Vec<Point>>(&format!("/api/runs/{}/points", api::enc(&name))).await {
                points.set(p);
            }
        });
    };
    load_runs();

    // при выборе запуска: точки графика, хвост лога и подписка на новые строки
    Effect::new(move |_| {
        let Some(name) = selected.get() else { return };
        generation.update_value(|g| *g += 1);
        let my_gen = generation.get_value();
        load_points(name.clone());
        spawn_local(async move {
            let url = format!("/api/runs/{}/log?tail=300", api::enc(&name));
            log.set(api::get::<Vec<String>>(&url).await.unwrap_or_default());
            let Ok(stream) = api::events::<Vec<String>>(&format!("/api/runs/{}/log/stream", api::enc(&name))) else { return };
            let mut stream = Box::pin(stream);
            while let Some(lines) = stream.next().await {
                if generation.get_value() != my_gen {
                    break; // выбран другой запуск — поток закрывается
                }
                log.update(|l| {
                    l.extend(lines);
                    let extra = l.len().saturating_sub(1000);
                    l.drain(..extra);
                });
            }
        });
    });

    // график и список запусков обновляются сами, пока вкладка открыта
    if let Ok(handle) = set_interval_with_handle(
        move || {
            load_runs();
            if let Some(name) = selected.get_untracked() {
                load_points(name);
            }
        },
        Duration::from_secs(15),
    ) {
        on_cleanup(move || handle.clear());
    }

    view! {
        <section class="training">
            <div class="runs">
                {move || runs.get().into_iter().map(|r| {
                    let name = r.name.clone();
                    let is_sel = { let name = name.clone(); move || selected.get().as_deref() == Some(name.as_str()) };
                    let info = format!(
                        "{}{}{}",
                        r.last_step.map(|s| format!("шаг {s}")).unwrap_or_default(),
                        r.best_val.map(|v| format!(" · val {v:.3}")).unwrap_or_default(),
                        if r.active { " · идёт" } else { "" },
                    );
                    view! {
                        <button class:active=is_sel on:click=move |_| selected.set(Some(name.clone()))>
                            <b>{r.name.clone()}</b><br/><span class="small">{info}</span>
                        </button>
                    }
                }).collect_view()}
            </div>
            {move || error.get().map(|e| view! { <div class="error">{e}</div> })}
            {move || chart(&points.get())}
            <h3>"Лог"</h3>
            <pre class="log">{move || log.get().join("\n")}</pre>
        </section>
    }
}

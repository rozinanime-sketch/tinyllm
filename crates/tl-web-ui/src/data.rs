//! Данные: что собрано в базе, поиск по фрагментам, словарь русских имён.

use leptos::prelude::*;
use leptos::task::spawn_local;
use tl_web_api::{Alias, CollectionStats, SearchHit};

use crate::api;

#[component]
pub fn Data() -> impl IntoView {
    let stats = RwSignal::new(Vec::<CollectionStats>::new());
    let query = RwSignal::new(String::new());
    let hits = RwSignal::new(None::<Vec<SearchHit>>);
    let alias_filter = RwSignal::new(String::new());
    let aliases = RwSignal::new(Vec::<Alias>::new());
    let error = RwSignal::new(None::<String>);

    spawn_local(async move {
        match api::get::<Vec<CollectionStats>>("/api/data/stats").await {
            Ok(s) => stats.set(s),
            Err(e) => error.set(Some(e)),
        }
    });
    let load_aliases = move || {
        let f = alias_filter.get_untracked();
        spawn_local(async move {
            if let Ok(a) = api::get::<Vec<Alias>>(&format!("/api/data/aliases?q={}", api::enc(&f))).await {
                aliases.set(a);
            }
        });
    };
    load_aliases();

    let search = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        let q = query.get_untracked();
        spawn_local(async move {
            match api::get::<Vec<SearchHit>>(&format!("/api/data/search?q={}", api::enc(&q))).await {
                Ok(h) => hits.set(Some(h)),
                Err(e) => error.set(Some(e)),
            }
        });
    };

    view! {
        <section class="data">
            <h3>"База"</h3>
            <table>
                <thead><tr><th>"коллекция"</th><th>"источник"</th><th>"документов"</th><th>"символов"</th></tr></thead>
                <tbody>{move || stats.get().into_iter().map(|s| view! {
                    <tr><td>{s.collection}</td><td>{s.source}</td><td>{s.documents}</td><td>{s.chars}</td></tr>
                }).collect_view()}</tbody>
            </table>

            <h3>"Поиск по фрагментам"</h3>
            <form class="row" on:submit=search>
                <input placeholder="например: Тереза Бабель" prop:value=move || query.get()
                    on:input=move |ev| query.set(event_target_value(&ev))/>
                <button type="submit">"Найти"</button>
            </form>
            {move || hits.get().map(|h| if h.is_empty() {
                view! { <p class="muted">"Ничего не найдено."</p> }.into_any()
            } else {
                h.into_iter().map(|h| view! {
                    <details class="source">
                        <summary>{format!("{:.2} · {}{}", h.score, h.title, if h.canon { "" } else { " · фанатское" })}</summary>
                        <pre>{h.text}</pre>
                    </details>
                }).collect_view().into_any()
            })}

            <h3>"Словарь имён"</h3>
            <div class="row">
                <input placeholder="фильтр: Амия, Kal'tsit…" prop:value=move || alias_filter.get()
                    on:input=move |ev| { alias_filter.set(event_target_value(&ev)); load_aliases(); }/>
            </div>
            <table>
                <thead><tr><th>"русское"</th><th>"в игре"</th><th>"вид"</th><th>"проверено"</th></tr></thead>
                <tbody>{move || aliases.get().into_iter().map(|a| view! {
                    <tr class:muted=!a.verified>
                        <td>{a.alias}</td><td>{a.canonical}</td><td>{a.kind}</td>
                        <td>{if a.verified { "да" } else { "нет" }}</td>
                    </tr>
                }).collect_view()}</tbody>
            </table>
            {move || error.get().map(|e| view! { <div class="error">{e}</div> })}
        </section>
    }
}

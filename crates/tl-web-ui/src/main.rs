//! Веб-интерфейс tinyllm на Leptos (WebAssembly): чат с источниками, обучение и логи,
//! модели, данные. Сервер — `tl-web`.

mod api;
mod chat;
mod data;
mod models;
mod training;

use leptos::prelude::*;

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Chat,
    Training,
    Models,
    Data,
}

#[component]
fn App() -> impl IntoView {
    let tab = RwSignal::new(Tab::Chat);
    let nav = move |t: Tab, label: &'static str| {
        view! { <button class:active=move || tab.get() == t on:click=move |_| tab.set(t)>{label}</button> }
    };
    view! {
        <header>
            <h1>"tinyllm"</h1>
            <nav>
                {nav(Tab::Chat, "Чат")}
                {nav(Tab::Training, "Обучение")}
                {nav(Tab::Models, "Модели")}
                {nav(Tab::Data, "Данные")}
            </nav>
        </header>
        <main>
            // чат не пересоздаётся при переключении вкладок: его поток событий живёт всегда
            <div class:hidden=move || tab.get() != Tab::Chat><chat::Chat/></div>
            {move || match tab.get() {
                Tab::Chat => ().into_any(),
                Tab::Training => view! { <training::Training/> }.into_any(),
                Tab::Models => view! { <models::Models/> }.into_any(),
                Tab::Data => view! { <data::Data/> }.into_any(),
            }}
        </main>
    }
}

fn main() {
    console_error_panic_hook::set_once();
    leptos::mount::mount_to_body(App);
}

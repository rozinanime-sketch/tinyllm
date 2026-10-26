//! Запросы к серверу tl-web.

use futures::{Stream, StreamExt};
use gloo_net::eventsource::futures::EventSource;
use gloo_net::http::{Request, Response};
use serde::de::DeserializeOwned;
use serde::Serialize;

async fn read<T: DeserializeOwned>(r: Response) -> Result<T, String> {
    if !r.ok() {
        let text = r.text().await.unwrap_or_default();
        return Err(if text.is_empty() { format!("HTTP {}", r.status()) } else { text });
    }
    r.json().await.map_err(|e| e.to_string())
}

pub async fn get<T: DeserializeOwned>(url: &str) -> Result<T, String> {
    read(Request::get(url).send().await.map_err(|e| e.to_string())?).await
}

pub async fn post<B: Serialize, T: DeserializeOwned>(url: &str, body: &B) -> Result<T, String> {
    let req = Request::post(url).json(body).map_err(|e| e.to_string())?;
    read(req.send().await.map_err(|e| e.to_string())?).await
}

/// Кодирует строку для параметра в URL.
pub fn enc(s: &str) -> String {
    js_sys::encode_uri_component(s).into()
}

/// Поток JSON-сообщений из Server-Sent Events. Соединение живёт, пока жив поток;
/// при обрыве браузер переподключается сам.
pub fn events<T: DeserializeOwned + 'static>(url: &str) -> Result<impl Stream<Item = T>, String> {
    let mut es = EventSource::new(url).map_err(|e| format!("{e:?}"))?;
    let sub = es.subscribe("message").map_err(|e| format!("{e:?}"))?;
    Ok(sub.filter_map(move |msg| {
        let _keep_alive = &es; // источник закрывается, когда поток удаляют
        let parsed = msg.ok().and_then(|(_, m)| m.data().as_string()).and_then(|d| serde_json::from_str(&d).ok());
        futures::future::ready(parsed)
    }))
}

//! Профилировщик обратного прохода: с `TL_PROFILE=1` копит время по типам операций.
//! Отчёт — `tl_tensor::profile_report()`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

static STATS: Mutex<Option<HashMap<&'static str, (Duration, usize)>>> = Mutex::new(None);

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TL_PROFILE").is_ok_and(|v| v != "0"))
}

pub(crate) fn record(name: &'static str, d: Duration) {
    let mut s = STATS.lock().unwrap();
    let e = s.get_or_insert_with(HashMap::new).entry(name).or_default();
    e.0 += d;
    e.1 += 1;
}

/// Таблица «операция — суммарное время — число вызовов», от самых долгих. Сбрасывает счётчики.
pub fn profile_report() -> String {
    let Some(stats) = STATS.lock().unwrap().take() else {
        return "profiling is off (set TL_PROFILE=1)\n".into();
    };
    let total: Duration = stats.values().map(|v| v.0).sum();
    let mut rows: Vec<_> = stats.into_iter().collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.1 .0));
    let mut out = format!("backward total {:.1} ms\n", total.as_secs_f64() * 1e3);
    for (name, (d, n)) in rows {
        out += &format!(
            "  {name:<14} {:>8.1} ms {:>5.1}%  ({n} calls)\n",
            d.as_secs_f64() * 1e3,
            100.0 * d.as_secs_f64() / total.as_secs_f64().max(1e-12)
        );
    }
    out
}

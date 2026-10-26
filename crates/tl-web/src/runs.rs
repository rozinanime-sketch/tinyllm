//! Запуски обучения: каталоги `data/models/<имя>/` с `log.csv` и текстовые логи
//! `data/models/<имя>-train.log` (так их пишет `tl-train` при запуске в фоне).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use tl_web_api::{Point, Run};

pub fn text_log(models_dir: &Path, name: &str) -> PathBuf {
    models_dir.join(format!("{name}-train.log"))
}

/// Имя запуска без попыток выйти за пределы каталога моделей.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_')
}

pub fn points(csv: &str) -> Vec<Point> {
    // step,lr,train_loss,val_loss,grad_norm,tokens_per_s — строки обучения и оценки идут вперемешку
    csv.lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let num = |i: usize| f.get(i).and_then(|v| v.parse::<f32>().ok());
            Some(Point { step: f.first()?.parse().ok()?, train_loss: num(2), val_loss: num(3) })
        })
        .collect()
}

fn modified_recently(path: &Path, within: Duration) -> bool {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .is_some_and(|age| age < within)
}

pub fn list(models_dir: &Path) -> Vec<Run> {
    let mut runs: Vec<Run> = fs::read_dir(models_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("log.csv").exists())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let csv_path = e.path().join("log.csv");
            let pts = points(&fs::read_to_string(&csv_path).ok()?);
            let log = text_log(models_dir, &name);
            Some(Run {
                active: modified_recently(&csv_path, Duration::from_secs(120)) || modified_recently(&log, Duration::from_secs(120)),
                has_log: log.exists(),
                last_step: pts.iter().map(|p| p.step).max(),
                best_val: pts.iter().filter_map(|p| p.val_loss).min_by(f32::total_cmp),
                name,
            })
        })
        .collect();
    runs.sort_by(|a, b| b.active.cmp(&a.active).then(a.name.cmp(&b.name)));
    runs
}

/// Последние `n` строк файла.
pub fn tail(path: &Path, n: usize) -> Vec<String> {
    let text = fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].iter().map(|s| s.to_string()).collect()
}

/// Новые полные строки файла после позиции `pos` (в байтах); возвращает и новую позицию.
pub fn read_new_lines(path: &Path, pos: u64) -> (Vec<String>, u64) {
    let Ok(bytes) = fs::read(path) else { return (Vec::new(), pos) };
    // файл перезаписали (новый запуск) — читаем с начала
    let pos = if (bytes.len() as u64) < pos { 0 } else { pos };
    let new = &bytes[pos as usize..];
    let Some(last_nl) = new.iter().rposition(|&b| b == b'\n') else { return (Vec::new(), pos) };
    let text = String::from_utf8_lossy(&new[..last_nl]);
    (text.lines().map(String::from).collect(), pos + last_nl as u64 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_csv_rows() {
        let csv = "step,lr,train_loss,val_loss,grad_norm,tokens_per_s\n25,0.1,8.1,,1.5,1600\n250,0.1,,4.9,,\n";
        let p = points(csv);
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].step, p[0].train_loss, p[0].val_loss), (25, Some(8.1), None));
        assert_eq!((p[1].step, p[1].train_loss, p[1].val_loss), (250, None, Some(4.9)));
    }

    #[test]
    fn rejects_path_tricks() {
        assert!(valid_name("small") && valid_name("debug-test"));
        assert!(!valid_name("../etc") && !valid_name("a/b") && !valid_name(""));
    }

    #[test]
    fn reads_only_complete_new_lines() {
        let dir = std::env::temp_dir().join(format!("tl-web-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let f = dir.join("log.txt");
        fs::write(&f, "a\nb\npart").unwrap();
        let (lines, pos) = read_new_lines(&f, 0);
        assert_eq!(lines, vec!["a", "b"]);
        fs::write(&f, "a\nb\npartial line\nc\n").unwrap();
        let (lines, _) = read_new_lines(&f, pos);
        assert_eq!(lines, vec!["partial line", "c"]);
        fs::remove_dir_all(&dir).unwrap();
    }
}

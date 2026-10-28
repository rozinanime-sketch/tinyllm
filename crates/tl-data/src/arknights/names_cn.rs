//! Китайские названия -> английские по игровым id: в китайской и английской выгрузке одни и те же
//! таблицы с одними ключами (`char_002_amiya` и там и там), так что пары точные — из самой игры.
//! Нужны для вопросов по-китайски: названия заменяются до переводчика, как русские имена.
//! Имена NPC — из сцен сюжета: сцены обеих выгрузок совпадают построчно, и у каждой реплики
//! есть имя говорящего («[name="烛骑士"]» ↔ «[name="The Candle Knight"]»).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::wiki::WikiName;
use crate::Result;

fn table(root: &Path, lang: &str, name: &str) -> Result<Value> {
    let path = root.join(lang).join("gamedata").join("excel").join(name);
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(serde_json::from_str(&text)?)
}

/// Пары (вид, китайское, английское) из выгрузок `root/cn` и `root/en`. Название, у которого в
/// одном виде несколько разных английских (бывает у врагов-вариантов), отбрасывается.
pub fn names(root: &Path) -> Result<Vec<WikiName>> {
    let t = |lang: &str, name: &str| table(root, lang, name);
    // (вид, таблица, путь к словарю записей, как достать название)
    type Get = fn(&Value) -> Option<&str>;
    let sources: [(&str, &str, &[&str], Get); 5] = [
        ("operator", "character_table.json", &[], |v| v["name"].as_str()),
        ("faction", "handbook_team_table.json", &[], |v| v["powerName"].as_str()),
        ("enemy", "enemy_handbook_table.json", &["enemyData"], |v| v["name"].as_str()),
        ("skill", "skill_table.json", &[], |v| v["levels"][0]["name"].as_str()),
        ("module", "uniequip_table.json", &["equipDict"], |v| v["uniEquipName"].as_str()),
    ];
    let mut out = Vec::new();
    for (kind, file, path, get) in sources {
        let (mut cn, mut en) = (t("cn", file)?, t("en", file)?);
        for key in path {
            cn = cn[*key].take();
            en = en[*key].take();
        }
        let (Some(cn), Some(en)) = (cn.as_object(), en.as_object()) else { continue };
        let mut seen: HashMap<&str, Option<&str>> = HashMap::new(); // китайское -> английское или конфликт
        for (id, c) in cn {
            // у операторов — только играбельные (char_…), токены и призывы — не имена
            if kind == "operator" && !id.starts_with("char_") {
                continue;
            }
            let (Some(zh), Some(e)) = (get(c), en.get(id).and_then(get)) else { continue };
            let (zh, e) = (zh.trim(), e.trim());
            if zh.is_empty() || e.is_empty() || zh == e {
                continue;
            }
            match seen.get(zh) {
                Some(Some(prev)) if *prev != e => {
                    seen.insert(zh, None);
                }
                Some(_) => {}
                None => {
                    seen.insert(zh, Some(e));
                }
            }
        }
        let mut pairs: Vec<(&str, &str)> = seen.into_iter().filter_map(|(zh, e)| e.map(|e| (zh, e))).collect();
        pairs.sort();
        out.extend(pairs.into_iter().map(|(zh, e)| WikiName {
            kind: kind.into(),
            page: format!("gamedata:{file}"),
            ru: zh.into(),
            en: e.into(),
            game_id: None,
        }));
    }
    let known: std::collections::HashSet<String> = out.iter().map(|n| n.ru.clone()).collect();
    out.extend(speakers(root)?.into_iter().filter(|n| !known.contains(&n.ru)));
    Ok(out)
}

/// Сколько раз пара «китайское имя -> английское» должна встретиться, чтобы ей верить.
const MIN_SPEAKER_LINES: usize = 3;
/// Какая доля реплик говорящего должна иметь одно и то же английское имя.
const MIN_SPEAKER_SHARE: f64 = 0.9;

/// Имена говорящих по сценам, совпадающим построчно (одинаковое число реплик). Подписи вроде
/// «???» или «士兵» (солдат) соответствуют разным людям — их отсекает доля одного имени.
fn speakers(root: &Path) -> Result<Vec<WikiName>> {
    let mut counts: HashMap<String, HashMap<String, usize>> = HashMap::new();
    let mut files = Vec::new();
    collect_files(&root.join("cn").join("gamedata").join("story"), &mut files);
    for cn in files {
        let rel = cn.strip_prefix(root.join("cn")).expect("under root/cn");
        let en = root.join("en").join(rel);
        let (Ok(c), Ok(e)) = (fs::read_to_string(&cn), fs::read_to_string(&en)) else { continue };
        let (c, e) = (named_lines(&c), named_lines(&e));
        if c.len() != e.len() {
            continue;
        }
        for ((zh, _), (en, _)) in c.into_iter().zip(e) {
            if let (Some(zh), Some(en)) = (zh, en) {
                *counts.entry(zh).or_default().entry(en).or_default() += 1;
            }
        }
    }
    let mut out = Vec::new();
    for (zh, ens) in counts {
        let total: usize = ens.values().sum();
        let Some((en, n)) = ens.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))) else { continue };
        let ok = n >= MIN_SPEAKER_LINES && n as f64 >= MIN_SPEAKER_SHARE * total as f64;
        if ok && zh != en && !en.is_empty() && !zh.is_empty() && !en.contains('?') && !zh.contains('?') {
            out.push(WikiName { kind: "character".into(), page: "gamedata:story".into(), ru: zh, en, game_id: None });
        }
    }
    out.sort_by(|a, b| a.ru.cmp(&b.ru));
    Ok(out)
}

/// Реплики и строки рассказчика сцены по порядку: (имя говорящего, если есть, текст).
pub fn named_lines(script: &str) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    for l in script.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let lower = l.to_lowercase();
        if let Some(rest) = lower.starts_with("[name=").then(|| &l[6..]) {
            let rest = rest.trim_start_matches('"');
            if let Some(end) = rest.find("\"]") {
                out.push((Some(rest[..end].trim().to_string()), rest[end + 2..].trim().to_string()));
            }
        } else if !l.starts_with('[') {
            out.push((None, l.to_string()));
        }
    }
    out
}

fn collect_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "txt") {
            out.push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_lines_keep_speakers_and_narration() {
        let s = "[HEADER(key=\"title_test\")] x\n[name=\"烛骑士\"]  不入流的诗集。\n[Dialog]\n旁白的一行\n";
        assert_eq!(named_lines(s), vec![(Some("烛骑士".into()), "不入流的诗集。".into()), (None, "旁白的一行".into())]);
    }
}

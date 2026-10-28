//! Лор из таблиц, где он лежит вперемешку с правилами: архив событий (дневники, новости,
//! журналы, места, описания артов), тексты мини-режимов событий, записки глав, амулеты
//! рогалика, Reclamation Algorithm, мебель базы, SSS. Строки с правилами («ATK +20%»,
//! `<@ba.vup>`) отбрасываются — остаётся только текст о мире.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Value};

use super::{arr, clean_multiline, obj, s, GameData};
use crate::{Document, Result};

/// Слова, по которым строка — правило игры, а не текст о мире.
const RULE_WORDS: &[&str] = &["ATK", "DEF", "ASPD", "RES", "SP", "HP", "DPS", "DP"];

/// Текст о мире (очищенный от разметки) или None, если это правило или слишком коротко.
fn narrative(raw: &str) -> Option<String> {
    // подсветка терминов (`<@ba.vup>`, `<$ba.stun>`) и подстановки чисел (`{atk:0%}`) — только в правилах
    if raw.contains("<@") || raw.contains("<$") || raw.contains('{') {
        return None;
    }
    let text = clean_multiline(raw);
    if text.contains('%') || text.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| RULE_WORDS.contains(&w)) {
        return None;
    }
    (text.split_whitespace().count() >= 6).then_some(text)
}

/// Все строки под полями `keys` (сами строки, списки строк, словари строк) — где бы в `v` они ни были.
fn collect(v: &Value, keys: &[&str], out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                if keys.contains(&k.as_str()) {
                    strings(x, out);
                } else {
                    collect(x, keys, out);
                }
            }
        }
        Value::Array(a) => a.iter().for_each(|x| collect(x, keys, out)),
        _ => {}
    }
}

fn strings(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::String(t) => out.push(t.clone()),
        Value::Array(a) => a.iter().for_each(|x| strings(x, out)),
        Value::Object(m) => m.values().for_each(|x| strings(x, out)),
        _ => {}
    }
}

/// Строки текста о мире без повторов, в исходном порядке.
fn narrative_lines(raw: Vec<String>, seen: &mut HashSet<String>) -> Vec<String> {
    raw.iter().filter_map(|r| narrative(r)).filter(|t| seen.insert(t.clone())).collect()
}

impl GameData {
    pub(super) fn archive(&self) -> Result<Vec<Document>> {
        let mut docs = Vec::new();
        // имена событий: activity_table.basicInfo[id].name
        let mut events: HashMap<String, String> = HashMap::new();
        let activity = self.table_opt("activity_table.json")?;
        if let Some(a) = &activity {
            for (id, info) in obj(&a["basicInfo"]) {
                let name = clean_multiline(s(info, "name"));
                if !name.is_empty() {
                    events.insert(id.clone(), name);
                }
            }
        }
        // и темы Integrated Strategies: «pic_rogue_1_10» — арт темы rogue_1
        if let Some(rogue) = self.table_opt("roguelike_topic_table.json")? {
            for (id, topic) in obj(&rogue["topics"]) {
                let name = clean_multiline(s(topic, "name"));
                if !name.is_empty() {
                    events.insert(id.clone(), format!("Integrated Strategies: {name}"));
                }
            }
        }
        // «act13side_file_1» -> событие act13side: самый длинный кусок id между «_» (обычно
        // начало, у артов рогалика — середина), который есть в списке; иначе весь id
        let event_of = |id: &str| -> String {
            let parts: Vec<&str> = id.split('_').collect();
            let n = parts.len();
            let mut spans: Vec<(usize, usize)> = (0..n).flat_map(|a| (a + 1..=n).map(move |b| (a, b))).collect();
            spans.sort_by_key(|&(a, b)| (std::cmp::Reverse(b - a), a));
            spans.into_iter().find_map(|(a, b)| events.get(&parts[a..b].join("_")).cloned()).unwrap_or_else(|| id.to_string())
        };
        // строки, уже попавшие в документы: одни тексты повторяются в нескольких таблицах
        let mut seen: HashSet<String> = HashSet::new();

        // 1. Архив событий: дневники, новости, журналы, места, описания артов, пересказы сцен
        if let Some(meta) = self.table_opt("story_review_meta_table.json")? {
            let res = &meta["actArchiveResData"];
            // (раздел, поле id, поле заголовка, поля текста)
            let parts: [(&str, &str, &[&str]); 6] = [
                ("stories", "desc", &["text"]),
                ("news", "desc", &["newsText", "content"]),
                ("logs", "", &["logDesc"]),
                ("landmarks", "landmarkName", &["landmarkDesc"]),
                ("pics", "desc", &["picDescription"]),
                ("avgs", "desc", &["rawBrief"]),
            ];
            for (part, title_key, text_keys) in parts {
                for (id, item) in obj(&res[part]) {
                    let mut raw = Vec::new();
                    collect(item, text_keys, &mut raw);
                    // дневник — один длинный текст с переносами строк: строки не дробим проверкой длины
                    let lines = narrative_lines(raw, &mut seen);
                    if lines.is_empty() {
                        continue;
                    }
                    let event = event_of(id);
                    let name = clean_multiline(s(item, title_key));
                    let title = if name.is_empty() { format!("Event archive: {event}") } else { format!("Event archive: {event} — {name}") };
                    let meta = json!({ "kind": "event_archive", "event": event, "part": part });
                    docs.push(self.doc(format!("archive:{id}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
                }
            }
        }

        // 2. Тексты мини-режимов событий: события, выборы, находки, диалоги посетителей, новости
        const EVENT_TEXT: &[&str] = &[
            "eventDesList", "choiceDesList", "treasureDesList", "storyDesList", "landmarkDesList", "techDesList",
            "customerDialogMap", "newsLines", "words", "questDesc", "storyDesc",
        ];
        let mut by_event: Vec<(String, Vec<String>)> = Vec::new();
        if let Some(a) = &activity {
            for (_, of_type) in obj(&a["activity"]) {
                for (id, act) in obj(of_type) {
                    let mut raw = Vec::new();
                    collect(act, EVENT_TEXT, &mut raw);
                    by_event.push((event_of(id), raw));
                }
            }
            for (id, fun) in obj(&a["actFunData"]) {
                let mut raw = Vec::new();
                collect(fun, &["text"], &mut raw);
                by_event.push((event_of(id), raw));
            }
        }
        if let Some(retro) = self.table_opt("retro_table.json")? {
            for (_, of_type) in obj(&retro["customData"]) {
                for (id, custom) in obj(of_type) {
                    let name = clean_multiline(s(&retro["retroActList"][id.as_str()], "name"));
                    let mut raw = Vec::new();
                    collect(custom, EVENT_TEXT, &mut raw);
                    collect(custom, &["mainlineDes", "techTreeBranchDesc"], &mut raw);
                    by_event.push((if name.is_empty() { id.clone() } else { name }, raw));
                }
            }
        }
        // одно событие бывает и в activity_table, и в retro_table: склеиваем по названию
        let mut merged: Vec<(String, Vec<String>)> = Vec::new();
        for (event, raw) in by_event {
            match merged.iter_mut().find(|(e, _)| *e == event) {
                Some((_, r)) => r.extend(raw),
                None => merged.push((event, raw)),
            }
        }
        for (event, raw) in merged {
            let lines = narrative_lines(raw, &mut seen);
            if lines.is_empty() {
                continue;
            }
            let title = format!("Event texts: {event}");
            let meta = json!({ "kind": "event_texts", "event": event });
            docs.push(self.doc(format!("eventtexts:{event}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
        }

        // 3. Записки глав сюжета (zone_table): «Unsigned Notebook» -> «Heidi's Notepad»
        if let Some(zones) = self.table_opt("zone_table.json")? {
            for (zone, g) in obj(&zones["zoneRecordGroupedData"]) {
                let u = &g["unlockData"];
                let name = [s(u, "finalName"), s(u, "initialName")].into_iter().map(clean_multiline).find(|n| !n.is_empty());
                let mut raw: Vec<String> = ["initialDes", "finalDes", "remindDes"].iter().map(|k| s(u, k).to_string()).collect();
                collect(&g["records"], &["textDesc"], &mut raw);
                let lines = narrative_lines(raw, &mut seen);
                let Some(name) = name.filter(|_| !lines.is_empty()) else { continue };
                let title = format!("Record: {name}");
                let meta = json!({ "kind": "zone_record", "zone": zone });
                docs.push(self.doc(format!("record:{zone}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
            }
        }

        // 4. Амулеты рогалика: описание, «надпись на обороте» и откуда он
        if let Some(charms) = self.table_opt("charm_table.json")? {
            for c in arr(&charms) {
                let name = clean_multiline(s(c, "name"));
                let lines = narrative_lines(["desc", "itemDesc", "itemUsage"].iter().map(|k| s(c, k).to_string()).collect(), &mut seen);
                if name.is_empty() || lines.is_empty() {
                    continue;
                }
                let title = format!("Charm: {name}");
                let meta = json!({ "kind": "charm", "name": name });
                docs.push(self.doc(format!("charm:{}", s(c, "id")), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
            }
        }

        // 5. Reclamation Algorithm: события, задания, места — одним документом на карту; предметы — по одному
        if let Some(sb) = self.table_opt("sandbox_perm_table.json")? {
            for (_, of_type) in obj(&sb["detail"]) {
                for (id, d) in obj(of_type) {
                    let mut raw = Vec::new();
                    collect(&d["eventSceneData"], &["desc"], &mut raw);
                    collect(&d["eventChoiceData"], &["desc"], &mut raw);
                    collect(&d["questData"], &["questDesc"], &mut raw);
                    collect(&d["stageData"], &["description"], &mut raw);
                    collect(&d["riftMainTargetData"], &["storyDesc"], &mut raw);
                    let lines = narrative_lines(raw, &mut seen);
                    if lines.is_empty() {
                        continue;
                    }
                    let title = format!("Reclamation Algorithm: {id}");
                    let meta = json!({ "kind": "sandbox", "map": id });
                    docs.push(self.doc(format!("sandbox:{id}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
                }
            }
            for (id, it) in obj(&sb["itemData"]) {
                let name = clean_multiline(s(it, "itemName"));
                let lines = narrative_lines(["itemUsage", "itemDesc"].iter().map(|k| s(it, k).to_string()).collect(), &mut seen);
                if name.is_empty() || lines.is_empty() {
                    continue;
                }
                let title = format!("Item: {name} (Reclamation Algorithm)");
                let meta = json!({ "kind": "item", "name": name });
                docs.push(self.doc(format!("sandboxitem:{id}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
            }
        }

        // 6. Мебель базы: по теме — описание темы и мебель «название: описание»
        if let Some(b) = self.table_opt("building_data.json")? {
            let custom = &b["customData"];
            let mut by_theme: HashMap<String, Vec<String>> = HashMap::new();
            let mut furniture: Vec<(&String, &Value)> = obj(&custom["furnitures"]);
            furniture.sort_by_key(|(id, f)| (s(f, "themeId").to_string(), s(f, "sortId").parse::<i64>().unwrap_or(0), id.to_string()));
            for (_, f) in furniture {
                let (name, desc) = (clean_multiline(s(f, "name")), s(f, "description"));
                if let Some(d) = narrative(desc).filter(|_| !name.is_empty()) {
                    by_theme.entry(s(f, "themeId").to_string()).or_default().push(format!("{name}: {d}"));
                }
            }
            let mut themes: Vec<(String, Vec<String>)> = by_theme.into_iter().collect();
            themes.sort();
            for (theme_id, lines) in themes {
                let t = &custom["themes"][theme_id.as_str()];
                let name = clean_multiline(s(t, "name"));
                let name = if name.is_empty() { "Other furniture".to_string() } else { name };
                let mut body = format!("Furniture: {name}\n");
                if let Some(d) = narrative(s(t, "desc")) {
                    body.push_str(&format!("{d}\n"));
                }
                body.push_str(&lines.join("\n"));
                let title = format!("Furniture: {name}");
                let meta = json!({ "kind": "furniture", "theme": name });
                docs.push(self.doc(format!("furniture:{theme_id}"), title, meta, body));
            }
        }

        // 7. SSS (Stationary Security Service): описание башни и её уровней
        if let Some(ct) = self.table_opt("climb_tower_table.json")? {
            let mut towers: Vec<(&String, &Value)> = obj(&ct["towers"]);
            towers.sort_by_key(|(id, _)| id.to_string());
            for (id, t) in towers {
                let name = clean_multiline(s(t, "name"));
                let mut raw = vec![s(t, "desc").to_string()];
                for lv in arr(&t["levels"]) {
                    let lv = &ct["levels"][lv.as_str().unwrap_or("")];
                    // «<color>Starting Danger Level: 0\n</color>Описание…» — без строки об уровне опасности
                    let desc = s(lv, "desc");
                    raw.push(desc.split_once("</color>").map_or(desc, |(_, r)| r).to_string());
                }
                let lines = narrative_lines(raw, &mut seen);
                if name.is_empty() || lines.is_empty() {
                    continue;
                }
                let sub = clean_multiline(s(t, "subName"));
                let title = if sub.is_empty() { format!("SSS: {name}") } else { format!("SSS: {name} ({sub})") };
                let meta = json!({ "kind": "sss", "name": name });
                docs.push(self.doc(format!("sss:{id}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
            }
        }
        Ok(docs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_are_not_lore() {
        assert_eq!(narrative("Vanguard and Sniper Operators' ATK +{atk:0%}, and inflict extra damage"), None);
        assert_eq!(narrative("Grants the relieving Operator <@ba.vup>+20%</> ATK and SP every 3 seconds"), None);
        assert_eq!(narrative("All Caster Operators recover 25 points of Corrosion Damage per second, HP +40%"), None);
        assert_eq!(
            narrative("<color=#d8d769>We'll face a Raid.</color> We refuse their terms, and insist on pressing on."),
            Some("We'll face a Raid. We refuse their terms, and insist on pressing on.".to_string())
        );
        assert_eq!(narrative("Too short to matter"), None);
    }
}

//! Источник: файлы игры Arknights (репозиторий ArknightsGameData).
//!
//! Берём сюжет (основная линия, ивенты, Operator Records) по `story_review_table.json`
//! и досье оперативников из `handbook_info_table.json`.

mod script;

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::{Document, Result, Source};
pub use script::{clean, script_to_text};

const COLLECTION: &str = "arknights";

pub struct GameData {
    /// Каталог `.../<lang>/gamedata`, внутри которого лежат `excel/` и `story/`.
    root: PathBuf,
    lang: String,
}

impl GameData {
    pub fn new(root: impl Into<PathBuf>, lang: &str) -> GameData {
        GameData { root: root.into(), lang: lang.to_string() }
    }

    fn table(&self, name: &str) -> Result<Value> {
        let path = self.root.join("excel").join(name);
        let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(serde_json::from_str(&text)?)
    }

    fn doc(&self, external_id: String, title: String, metadata: Value, body: String) -> Document {
        Document {
            collection: COLLECTION.into(),
            source: "gamedata".into(),
            external_id,
            title,
            url: None,
            canon: true,
            lang: self.lang.clone(),
            metadata,
            body,
        }
    }

    /// Сюжетные сцены. Каждый файл скрипта (например, «до» и «после» операции) — отдельный документ.
    fn stories(&self) -> Result<Vec<Document>> {
        let story_dir = self.root.join("story");
        let table = self.table("story_review_table.json")?;
        let mut docs = Vec::new();
        let mut missing = 0;
        for (group_id, group) in obj(&table) {
            let group_name = s(group, "name");
            let entry_type = s(group, "entryType");
            for st in arr(&group["infoUnlockDatas"]) {
                let txt = s(st, "storyTxt");
                let Some(script) = read_opt(&story_dir.join(format!("{txt}.txt"))) else {
                    missing += 1;
                    continue;
                };
                // "info/obt/main/x" лежит в каталоге "[uc]info/obt/main/x.txt"
                let summary = read_opt(&story_dir.join(format!("[uc]{}.txt", s(st, "storyInfo"))))
                    .map(|t| clean(&t))
                    .unwrap_or_default();
                let lines = script_to_text(&script);
                if lines.is_empty() {
                    continue;
                }

                let code = s(st, "storyCode");
                let name = s(st, "storyName");
                let tag = s(st, "avgTag");
                let scene = [code, name].iter().filter(|x| !x.is_empty()).cloned().collect::<Vec<_>>().join(" ");
                let title = match tag {
                    "" => format!("{group_name} — {scene}"),
                    _ => format!("{group_name} — {scene} ({tag})"),
                };
                let body = if summary.is_empty() {
                    format!("{title}\n\n{lines}")
                } else {
                    format!("{title}\n\n{summary}\n\n{lines}")
                };
                let meta = json!({
                    "kind": "story",
                    "group_id": group_id,
                    "group_name": group_name,
                    "entry_type": entry_type,
                    "story_code": code,
                    "avg_tag": tag,
                    "sort": st["storySort"],
                });
                docs.push(self.doc(format!("story:{txt}"), title, meta, body));
            }
        }
        if missing > 0 {
            eprintln!("arknights: {missing} story files listed in the table were not found, skipped");
        }
        Ok(docs)
    }

    /// Досье оперативников: базовая информация, медосмотр, архивные записи и т. д.
    fn operator_files(&self) -> Result<Vec<Document>> {
        let chars = self.table("character_table.json")?;
        let handbook = self.table("handbook_info_table.json")?;
        let mut docs = Vec::new();
        for (char_id, entry) in obj(&handbook["handbookDict"]) {
            let ch = &chars[char_id.as_str()];
            let name = match s(ch, "name") {
                "" => s(&handbook["npcDict"][char_id.as_str()], "name").to_string(),
                n => n.to_string(),
            };
            if name.is_empty() {
                continue;
            }

            let mut sections = Vec::new();
            for section in arr(&entry["storyTextAudio"]) {
                let texts: Vec<String> = arr(&section["stories"])
                    .iter()
                    .map(|st| clean_multiline(s(st, "storyText")))
                    .filter(|t| !t.is_empty())
                    .collect();
                if !texts.is_empty() {
                    sections.push(format!("[{}]\n{}", s(section, "storyTitle"), texts.join("\n")));
                }
            }
            if sections.is_empty() {
                continue;
            }

            let profession = profession_name(s(ch, "profession"));
            let nation = s(ch, "nationId");
            let mut header = format!("Operator file: {name}");
            match (profession.as_str(), nation) {
                ("", "") => {}
                (p, "") => header.push_str(&format!(" ({p})")),
                ("", n) => header.push_str(&format!(" ({n})")),
                (p, n) => header.push_str(&format!(" ({p}, {n})")),
            }
            for line in [s(ch, "itemUsage"), s(ch, "itemDesc")] {
                if !line.is_empty() {
                    header.push('\n');
                    header.push_str(&clean(line));
                }
            }

            let meta = json!({
                "kind": "operator_file",
                "char_id": char_id,
                "name": name,
                "profession": profession,
                "nation": nation,
                "group": ch["groupId"],
                "team": ch["teamId"],
            });
            let body = format!("{header}\n\n{}", sections.join("\n\n"));
            docs.push(self.doc(format!("operator:{char_id}"), format!("Operator file: {name}"), meta, body));
        }
        Ok(docs)
    }
}

impl Source for GameData {
    fn name(&self) -> &str {
        "arknights-gamedata"
    }

    fn documents(&self) -> Result<Vec<Document>> {
        let mut docs = self.stories()?;
        docs.extend(self.operator_files()?);
        Ok(docs)
    }
}

// ---------------------------------------------------------------------------
// мелкие помощники для serde_json и файлов
// ---------------------------------------------------------------------------

fn obj(v: &Value) -> Vec<(&String, &Value)> {
    v.as_object().map(|m| m.iter().collect()).unwrap_or_default()
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}

/// Строковое поле или "" (если поля нет или там null).
fn s<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or("")
}

fn read_opt(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

/// Как `clean`, но сохраняет переносы строк (в досье они разделяют поля).
fn clean_multiline(s: &str) -> String {
    s.lines().map(clean).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

/// Внутреннее имя класса из файлов игры -> как класс называется в самой игре.
fn profession_name(id: &str) -> String {
    match id {
        "PIONEER" => "Vanguard".into(),
        "WARRIOR" => "Guard".into(),
        "TANK" => "Defender".into(),
        "SPECIAL" => "Specialist".into(),
        "SUPPORT" => "Supporter".into(),
        other => title_case(other), // SNIPER, CASTER, MEDIC совпадают
    }
}

/// "CASTER" -> "Caster"
fn title_case(s: &str) -> String {
    let lower = s.to_lowercase();
    let mut chars = lower.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

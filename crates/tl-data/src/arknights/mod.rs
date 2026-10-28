//! Источник: файлы игры Arknights (репозиторий ArknightsGameData).
//!
//! Берём сюжет (основная линия, ивенты, Operator Records) по `story_review_table.json`,
//! досье оперативников из `handbook_info_table.json`, а если таблицы есть — ещё реплики
//! операторов (`charword_table.json`), модули (`uniequip_table.json`), врагов
//! (`enemy_handbook_table.json`), навыки и таланты (`skill_table.json`), предметы, наряды,
//! медали, этапы, фракции, подсказки о мире,
//! тексты Integrated Strategies и сюжет вне списка сцен (режимы, сайд-истории ивентов).

mod archive;
pub mod names_cn;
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

    fn doc(&self, external_id: String, title: String, mut metadata: Value, body: String) -> Document {
        // всё из выгрузки игры — высший уровень доверия
        metadata["trust"] = json!(crate::trust::GAME);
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

impl GameData {
    /// Таблица, если файл есть (у старых выгрузок части таблиц нет — тогда пропускаем).
    fn table_opt(&self, name: &str) -> Result<Option<Value>> {
        if self.root.join("excel").join(name).exists() {
            self.table(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Имя оператора по id (из character_table).
    fn char_names(&self) -> Result<std::collections::HashMap<String, String>> {
        let chars = self.table("character_table.json")?;
        Ok(obj(&chars).into_iter().map(|(id, c)| (id.clone(), s(c, "name").to_string())).filter(|(_, n)| !n.is_empty()).collect())
    }

    /// Реплики операторов: один документ на оператора, строки «[Название реплики] текст»
    /// (без «Имя:», чтобы не путать с диалогами сцен).
    fn voice_lines(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("charword_table.json")? else { return Ok(Vec::new()) };
        let names = self.char_names()?;
        let mut by_char: std::collections::BTreeMap<String, Vec<(i64, String)>> = Default::default();
        for (_, w) in obj(&table["charWords"]) {
            // реплики нарядов (wordKey — id наряда) повторяют основные или к ним не относятся
            if s(w, "wordKey") != s(w, "charId") {
                continue;
            }
            let text = clean(s(w, "voiceText"));
            if text.is_empty() {
                continue;
            }
            let line = format!("[{}] {text}", clean(s(w, "voiceTitle")));
            by_char.entry(s(w, "charId").to_string()).or_default().push((w["voiceIndex"].as_i64().unwrap_or(0), line));
        }
        let mut docs = Vec::new();
        for (char_id, mut lines) in by_char {
            let Some(name) = names.get(&char_id) else { continue };
            lines.sort();
            lines.dedup_by(|a, b| a.1 == b.1);
            let body = format!("Voice lines: {name}\n{}", lines.into_iter().map(|(_, l)| l).collect::<Vec<_>>().join("\n"));
            let meta = json!({ "kind": "voice_lines", "char_id": char_id, "name": name });
            docs.push(self.doc(format!("voice:{char_id}"), format!("Voice lines: {name}"), meta, body));
        }
        Ok(docs)
    }

    /// Модули: описание (часто короткая история о прошлом оператора). Начальные модули
    /// (type INITIAL) у всех одинаковые — пропускаем.
    fn modules(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("uniequip_table.json")? else { return Ok(Vec::new()) };
        let names = self.char_names()?;
        let mut docs = Vec::new();
        for (id, e) in obj(&table["equipDict"]) {
            if s(e, "type") == "INITIAL" {
                continue;
            }
            let desc = clean_multiline(s(e, "uniEquipDesc"));
            let (Some(op), false) = (names.get(s(e, "charId")), desc.is_empty()) else { continue };
            let title = format!("Module: {} ({op})", clean(s(e, "uniEquipName")));
            let meta = json!({ "kind": "module", "char_id": s(e, "charId"), "name": op, "module": s(e, "uniEquipName") });
            docs.push(self.doc(format!("module:{id}"), title.clone(), meta, format!("{title}\n{desc}")));
        }
        Ok(docs)
    }

    /// Враги из справочника: уровень, описание, способности.
    fn enemies(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("enemy_handbook_table.json")? else { return Ok(Vec::new()) };
        let mut docs = Vec::new();
        for (id, e) in obj(&table["enemyData"]) {
            let name = clean(s(e, "name"));
            let desc = clean_multiline(s(e, "description"));
            if name.is_empty() || desc.is_empty() || e["hideInHandbook"].as_bool() == Some(true) {
                continue;
            }
            let level = match s(e, "enemyLevel") {
                "NORMAL" => "Normal",
                "ELITE" => "Elite",
                "BOSS" => "Leader",
                other => other,
            };
            let mut body = format!("Enemy: {name} ({level})\n{desc}");
            let abilities: Vec<String> = arr(&e["abilityList"]).iter().map(|a| clean(s(a, "text"))).filter(|t| !t.is_empty()).collect();
            if !abilities.is_empty() {
                body.push_str(&format!("\n[Abilities] {}", abilities.join(" ")));
            }
            let meta = json!({ "kind": "enemy", "enemy_id": id, "name": name, "level": level });
            docs.push(self.doc(format!("enemy:{id}"), format!("Enemy: {name}"), meta, body));
        }
        Ok(docs)
    }
}

/// Подставляет числа навыка в описание: `{attack_speed}`, `{atk:0%}`, `{-def:0.0%}` — значения
/// из blackboard (ключи без учёта регистра); проценты ×100. Неизвестные ключи остаются как есть.
pub fn fill_blackboard(desc: &str, board: &[Value]) -> String {
    let lookup = |key: &str| {
        board.iter().find(|b| s(b, "key").eq_ignore_ascii_case(key)).and_then(|b| b["value"].as_f64())
    };
    let num = |v: f64| {
        let r = (v * 100.0).round() / 100.0;
        if r.fract() == 0.0 { format!("{}", r as i64) } else { format!("{r}").trim_end_matches('0').to_string() }
    };
    let mut out = String::with_capacity(desc.len());
    let mut rest = desc;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        let Some(j) = tail.find('}') else {
            out.push_str(&rest[i..]);
            return out;
        };
        let inner = &tail[..j];
        let (neg, inner2) = inner.strip_prefix('-').map_or((false, inner), |x| (true, x));
        let (key, fmt) = inner2.split_once(':').unwrap_or((inner2, ""));
        match lookup(key) {
            Some(v) => {
                let v = if neg { -v } else { v };
                if fmt.contains('%') {
                    out.push_str(&format!("{}%", num(v * 100.0)));
                } else {
                    out.push_str(&num(v));
                }
            }
            None => {
                out.push('{');
                out.push_str(inner);
                out.push('}');
            }
        }
        rest = &tail[j + 1..];
    }
    out.push_str(rest);
    out
}

/// Каталоги сюжета, которые не берём, если файла нет в списке сцен: обучение и подсказки
/// по игре, а `[uc]info` — краткие содержания (они уже в начале сцен).
const STORY_SKIP: &[&str] = &["[uc]info", "obt/tutorial", "obt/guide"];

impl GameData {
    /// Сюжет, которого нет в story_review_table: Integrated Strategies, Reclamation Algorithm,
    /// записи, сайд-истории ивентов. Название — по режиму и имени файла.
    fn extra_stories(&self) -> Result<Vec<Document>> {
        let story_dir = self.root.join("story");
        let table = self.table("story_review_table.json")?;
        let used: std::collections::HashSet<String> = obj(&table)
            .into_iter()
            .flat_map(|(_, g)| arr(&g["infoUnlockDatas"]).iter().map(|st| s(st, "storyTxt").to_string()))
            .collect();
        let mut files = Vec::new();
        collect_txt(&story_dir, &story_dir, &mut files);
        files.sort();
        let mut docs = Vec::new();
        for rel in files {
            let id = rel.trim_end_matches(".txt").to_string();
            if used.contains(&id) || STORY_SKIP.iter().any(|p| id.starts_with(p)) || id.contains("tutorial") || id.contains("training") {
                continue;
            }
            let Some(script) = read_opt(&story_dir.join(&rel)) else { continue };
            let lines = script_to_text(&script);
            // совсем короткие — служебные вставки
            if lines.split_whitespace().count() < 30 {
                continue;
            }
            let mode = if id.starts_with("obt/rogue") {
                "Integrated Strategies"
            } else if id.starts_with("obt/sandboxperm") {
                "Reclamation Algorithm"
            } else if id.starts_with("obt/record") {
                "Record"
            } else if id.starts_with("activities") {
                "Event story"
            } else {
                "Story"
            };
            let stem = id.rsplit('/').next().unwrap_or(&id);
            let title = format!("{mode} — {stem}");
            let meta = json!({ "kind": "story_extra", "mode": mode, "file": id });
            docs.push(self.doc(format!("story:{id}"), title.clone(), meta, format!("{title}\n\n{lines}")));
        }
        Ok(docs)
    }

    /// Навыки и таланты оператора: класс и подкласс, фракция, черта класса, таланты и навыки
    /// на последнем уровне (с подставленными числами, SP и длительностью).
    fn operator_skills(&self) -> Result<Vec<Document>> {
        let Some(skills) = self.table_opt("skill_table.json")? else { return Ok(Vec::new()) };
        let chars = self.table("character_table.json")?;
        let teams = self.table_opt("handbook_team_table.json")?.unwrap_or(Value::Null);
        let subprof = self.table_opt("uniequip_table.json")?.map(|t| t["subProfDict"].clone()).unwrap_or(Value::Null);
        let team_name = |id: &str| -> String {
            match s(&teams[id], "powerName") {
                "" => String::new(),
                n => clean(n),
            }
        };
        let mut docs = Vec::new();
        for (char_id, ch) in obj(&chars) {
            let name = clean(s(ch, "name"));
            let prof = s(ch, "profession");
            if !char_id.starts_with("char_") || name.is_empty() || matches!(prof, "TOKEN" | "TRAP" | "") {
                continue;
            }
            let mut lines = vec![format!("Skills and talents: {name}")];
            let sub = clean(s(&subprof[s(ch, "subProfessionId")], "subProfessionName"));
            let class = profession_name(prof);
            lines.push(if sub.is_empty() { format!("[Class] {class}") } else { format!("[Class] {class} ({sub})") });
            let factions: Vec<String> = ["nationId", "groupId", "teamId"].iter().map(|k| team_name(s(ch, k))).filter(|n| !n.is_empty()).collect();
            if !factions.is_empty() {
                lines.push(format!("[Faction] {}", factions.join(", ")));
            }
            let trait_desc = clean(s(ch, "description"));
            if !trait_desc.is_empty() {
                lines.push(format!("[Trait] {trait_desc}"));
            }
            for t in arr(&ch["talents"]) {
                let Some(c) = arr(&t["candidates"]).last() else { continue };
                let (tn, td) = (clean(s(c, "name")), clean(&fill_blackboard(s(c, "description"), arr(&c["blackboard"]))));
                if !tn.is_empty() && !td.is_empty() && !tn.contains('？') {
                    lines.push(format!("[Talent] {tn}: {td}"));
                }
            }
            for sk in arr(&ch["skills"]) {
                let id = s(sk, "skillId");
                let Some(lv) = arr(&skills[id]["levels"]).last() else { continue };
                let sn = clean(s(lv, "name"));
                let sd = clean(&fill_blackboard(s(lv, "description"), arr(&lv["blackboard"])));
                if sn.is_empty() || sd.is_empty() {
                    continue;
                }
                let mut extra = Vec::new();
                if let Some(sp) = lv["spData"]["spCost"].as_f64() {
                    extra.push(format!("SP {}", sp as i64));
                }
                if let Some(d) = lv["duration"].as_f64().filter(|d| *d > 0.0) {
                    extra.push(format!("duration {d}s"));
                }
                let tail = if extra.is_empty() { String::new() } else { format!(" ({})", extra.join(", ")) };
                lines.push(format!("[Skill] {sn}: {sd}{tail}"));
            }
            let meta = json!({ "kind": "operator_skills", "char_id": char_id, "name": name, "factions": factions });
            docs.push(self.doc(format!("skills:{char_id}"), format!("Skills and talents: {name}"), meta, lines.join("\n")));
        }
        Ok(docs)
    }

    /// Предметы с описанием: «Item: имя», назначение и описание.
    fn items(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("item_table.json")? else { return Ok(Vec::new()) };
        let mut docs = Vec::new();
        for (id, it) in obj(&table["items"]) {
            let (name, desc) = (clean(s(it, "name")), clean_multiline(s(it, "description")));
            if name.is_empty() || desc.is_empty() {
                continue;
            }
            let usage = clean(s(it, "usage"));
            let body = [format!("Item: {name}"), usage, desc].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join("\n");
            let meta = json!({ "kind": "item", "item_id": id, "name": name });
            docs.push(self.doc(format!("item:{id}"), format!("Item: {name}"), meta, body));
        }
        Ok(docs)
    }

    /// Наряды: описание наряда (часто кусочек лора) и подпись.
    fn outfits(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("skin_table.json")? else { return Ok(Vec::new()) };
        let mut docs = Vec::new();
        for (id, sk) in obj(&table["charSkins"]) {
            let d = &sk["displaySkin"];
            let op = clean(s(d, "modelName"));
            let name = match clean(s(d, "skinName")) {
                n if n.is_empty() => clean(s(d, "skinGroupName")),
                n => n,
            };
            let texts: Vec<String> =
                ["content", "dialog", "description", "usage"].iter().map(|k| clean_multiline(s(d, k))).filter(|t| !t.is_empty()).collect();
            if op.is_empty() || texts.is_empty() {
                continue;
            }
            let title = format!("Outfit: {name} ({op})");
            let meta = json!({ "kind": "outfit", "skin_id": id, "name": op });
            docs.push(self.doc(format!("outfit:{id}"), title.clone(), meta, format!("{title}\n{}", texts.join("\n"))));
        }
        Ok(docs)
    }

    /// Медали: по документу на вид медалей, строки «[название] описание (как получить)».
    fn medals(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("medal_table.json")? else { return Ok(Vec::new()) };
        let mut by_type: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for m in arr(&table["medalList"]) {
            let (name, desc) = (clean(s(m, "medalName")), clean(s(m, "description")));
            if name.is_empty() || desc.is_empty() || m["isHidden"].as_bool() == Some(true) {
                continue;
            }
            let how = clean(s(m, "getMethod"));
            let line = if how.is_empty() { format!("[{name}] {desc}") } else { format!("[{name}] {desc} ({how})") };
            by_type.entry(s(m, "medalType").to_string()).or_default().push(line);
        }
        Ok(by_type
            .into_iter()
            .map(|(t, lines)| {
                let title = format!("Medals: {t}");
                let meta = json!({ "kind": "medals", "type": t });
                self.doc(format!("medals:{t}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n")))
            })
            .collect())
    }

    /// Этапы: по документу на зону (главу, ивент), строки «код название: описание».
    /// Сложные и прочие варианты этапа (id с «#») пропускаем.
    fn stages(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("stage_table.json")? else { return Ok(Vec::new()) };
        let mut by_zone: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for (id, st) in obj(&table["stages"]) {
            let desc = clean(s(st, "description"));
            if id.contains('#') || desc.is_empty() {
                continue;
            }
            let line = format!("{} {}: {desc}", s(st, "code"), clean(s(st, "name")));
            by_zone.entry(s(st, "zoneId").to_string()).or_default().push(line);
        }
        Ok(by_zone
            .into_iter()
            .map(|(zone, mut lines)| {
                lines.sort();
                let title = format!("Stages: {zone}");
                let meta = json!({ "kind": "stages", "zone": zone });
                self.doc(format!("stages:{zone}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n")))
            })
            .collect())
    }

    /// Фракции (одним списком) и подсказки о мире Терры (по документу на подсказку).
    fn world(&self) -> Result<Vec<Document>> {
        let mut docs = Vec::new();
        if let Some(teams) = self.table_opt("handbook_team_table.json")? {
            let names: Vec<String> =
                obj(&teams).into_iter().map(|(_, t)| clean(s(t, "powerName"))).filter(|n| !n.is_empty() && n != "No team").collect();
            if !names.is_empty() {
                let meta = json!({ "kind": "factions" });
                docs.push(self.doc("factions".into(), "Factions".into(), meta, format!("Factions\n{}", names.join("\n"))));
            }
        }
        if let Some(tips) = self.table_opt("tip_table.json")? {
            for t in arr(&tips["worldViewTips"]) {
                let (title, desc) = (clean(s(t, "title")), clean_multiline(s(t, "description")));
                if !title.is_empty() && !desc.is_empty() {
                    let meta = json!({ "kind": "world_tip", "name": title });
                    docs.push(self.doc(format!("worldtip:{title}"), format!("Terra: {title}"), meta, format!("Terra: {title}\n{desc}")));
                }
            }
        }
        Ok(docs)
    }

    /// Integrated Strategies: на каждую тему — находки (реликвии), события и концовки.
    fn roguelike(&self) -> Result<Vec<Document>> {
        let Some(table) = self.table_opt("roguelike_topic_table.json")? else { return Ok(Vec::new()) };
        let mut docs = Vec::new();
        for (topic_id, topic) in obj(&table["topics"]) {
            let topic_name = clean(s(topic, "name"));
            let d = &table["details"][topic_id.as_str()];
            let mut parts: Vec<(&str, Vec<String>)> = Vec::new();
            let items: Vec<String> = obj(&d["items"])
                .into_iter()
                .filter_map(|(_, it)| {
                    let (name, desc, usage) = (clean(s(it, "name")), clean(s(it, "description")), clean(s(it, "usage")));
                    (!name.is_empty() && !desc.is_empty()).then(|| format!("[{name}] {usage} {desc}").replace("  ", " "))
                })
                .collect();
            parts.push(("finds", items));
            let scenes: Vec<String> = obj(&d["choiceScenes"])
                .into_iter()
                .filter_map(|(_, sc)| {
                    let (title, desc) = (clean(s(sc, "title")), clean(s(sc, "description")));
                    (!title.is_empty() && !desc.is_empty()).then(|| format!("[{title}] {desc}"))
                })
                .collect();
            parts.push(("events", scenes));
            let endings: Vec<String> = obj(&d["endings"])
                .into_iter()
                .filter_map(|(_, e)| {
                    let (name, desc) = (clean(s(e, "name")), clean(s(e, "desc")));
                    (!name.is_empty() && !desc.is_empty()).then(|| format!("[{name}] {desc}"))
                })
                .collect();
            parts.push(("endings", endings));
            for (what, mut lines) in parts {
                if lines.is_empty() {
                    continue;
                }
                lines.sort();
                lines.dedup();
                let title = format!("Integrated Strategies: {topic_name} — {what}");
                let meta = json!({ "kind": "roguelike", "topic": topic_id, "part": what });
                docs.push(self.doc(format!("rogue:{topic_id}:{what}"), title.clone(), meta, format!("{title}\n{}", lines.join("\n"))));
            }
        }
        Ok(docs)
    }
}

/// Все .txt под `dir` — пути относительно `root`.
fn collect_txt(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_txt(root, &p, out);
        } else if p.extension().is_some_and(|x| x == "txt") {
            if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_string_lossy().into_owned());
            }
        }
    }
}

impl Source for GameData {
    fn name(&self) -> &str {
        "arknights-gamedata"
    }

    fn documents(&self) -> Result<Vec<Document>> {
        let mut docs = self.stories()?;
        docs.extend(self.operator_files()?);
        docs.extend(self.voice_lines()?);
        docs.extend(self.modules()?);
        docs.extend(self.enemies()?);
        docs.extend(self.operator_skills()?);
        docs.extend(self.extra_stories()?);
        docs.extend(self.items()?);
        docs.extend(self.outfits()?);
        docs.extend(self.medals()?);
        docs.extend(self.stages()?);
        docs.extend(self.world()?);
        docs.extend(self.roguelike()?);
        docs.extend(self.archive()?);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skill_numbers_are_filled_in() {
        let board = vec![json!({"key": "attack_speed", "value": 90.0}), json!({"key": "atk", "value": 0.35}), json!({"key": "def", "value": 0.2})];
        assert_eq!(fill_blackboard("ASPD +{attack_speed}", &board), "ASPD +90");
        assert_eq!(fill_blackboard("ATK +{atk:0%}, DEF {-def:0.0%}", &board), "ATK +35%, DEF -20%");
        assert_eq!(fill_blackboard("{unknown} stays", &board), "{unknown} stays");
    }
}

//! Китайские названия -> английские по игровым id: в китайской и английской выгрузке одни и те же
//! таблицы с одними ключами (`char_002_amiya` и там и там), так что пары точные — из самой игры.
//! Нужны для вопросов по-китайски: названия заменяются до переводчика, как русские имена.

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
    Ok(out)
}

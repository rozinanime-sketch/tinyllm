//! Русские названия из русской вики Arknights (arknights.wiki.gg/ru) через MediaWiki API.
//!
//! У операторов, персонажей, фракций, мест и рас в карточке есть русское и английское
//! название (`|имя = Амия`, `|англ = Amiya`), а у операторов ещё и внутренний id игры
//! (`|внутреннее имя = char_002_amiya`), по которому их можно надёжно сверить с нашей базой.

use std::thread::sleep;
use std::time::Duration;

use serde_json::Value;

use crate::Result;

pub const RU_WIKI_API: &str = "https://arknights.wiki.gg/ru/api.php";
/// Английская вики: биографии персонажей (см. [`crate::characters`]).
pub const EN_WIKI_API: &str = "https://arknights.wiki.gg/api.php";
const USER_AGENT: &str = "tinyllm-data/0.1 (personal non-commercial project)";
/// Пауза между запросами: не нагружаем чужой сервер.
const PAUSE: Duration = Duration::from_millis(1000);

/// Карточки, из которых берём названия: (шаблон, вид сущности).
pub const INFOBOXES: &[(&str, &str)] = &[
    ("Инфобокс оператор", "operator"),
    ("Инфобокс персонаж", "character"),
    ("Инфобокс фракция", "faction"),
    ("Инфобокс место", "place"),
    ("Инфобокс раса", "race"),
];

#[derive(Clone, Debug, PartialEq)]
pub struct WikiName {
    pub kind: String,
    pub page: String,
    pub ru: String,
    pub en: String,
    /// Внутренний id игры (только у операторов).
    pub game_id: Option<String>,
}

fn get(api: &str, params: &[(&str, &str)]) -> Result<Value> {
    let mut req = ureq::get(api).set("User-Agent", USER_AGENT).timeout(Duration::from_secs(60));
    for (k, v) in params {
        req = req.query(k, v);
    }
    let v: Value = req.call()?.into_json()?;
    sleep(PAUSE);
    Ok(v)
}

/// Названия всех статей вики `api`, где используется шаблон `title` (с пространством имён).
pub(crate) fn pages_with_template(api: &str, title: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cont: Option<String> = None;
    loop {
        let mut params = vec![
            ("action", "query"),
            ("list", "embeddedin"),
            ("eititle", title),
            ("einamespace", "0"),
            ("eilimit", "500"),
            ("format", "json"),
        ];
        if let Some(c) = &cont {
            params.push(("eicontinue", c.as_str()));
        }
        let v = get(api, &params)?;
        for p in v["query"]["embeddedin"].as_array().into_iter().flatten() {
            if let Some(t) = p["title"].as_str() {
                out.push(t.to_string());
            }
        }
        match v["continue"]["eicontinue"].as_str() {
            Some(c) => cont = Some(c.to_string()),
            None => return Ok(out),
        }
    }
}

/// Викитекст страниц, пачками по 50 (предел API для содержимого).
pub(crate) fn wikitexts(api: &str, titles: &[String]) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for batch in titles.chunks(50) {
        let joined = batch.join("|");
        let v = get(api, &[
            ("action", "query"),
            ("prop", "revisions"),
            ("rvprop", "content"),
            ("rvslots", "main"),
            ("titles", &joined),
            ("format", "json"),
        ])?;
        for p in v["query"]["pages"].as_object().into_iter().flat_map(|m| m.values()) {
            let (Some(title), Some(text)) = (p["title"].as_str(), p["revisions"][0]["slots"]["main"]["*"].as_str()) else {
                continue;
            };
            out.push((title.to_string(), text.to_string()));
        }
    }
    Ok(out)
}

/// Значение поля `|ключ = значение` внутри блока шаблона, без вики-разметки.
fn field(block: &str, keys: &[&str]) -> Option<String> {
    for line in block.lines() {
        let Some(rest) = line.trim().strip_prefix('|') else { continue };
        let Some((k, v)) = rest.split_once('=') else { continue };
        if keys.contains(&k.trim()) {
            let v = clean_markup(v);
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

/// `[[Родос Айленд|Родоса]]` -> `Родоса`, `''курсив''` -> `курсив`, `<br>` и уточнения в скобках убираются.
pub fn clean_markup(v: &str) -> String {
    let mut s = v.replace("''", "");
    while let (Some(a), Some(b)) = (s.find("[["), s.find("]]")) {
        if b < a {
            break;
        }
        let inner = &s[a + 2..b];
        let shown = inner.rsplit('|').next().unwrap_or(inner).to_string();
        s.replace_range(a..b + 2, &shown);
    }
    // несколько вариантов через <br> — берём первый
    let s = s.split("<br").next().unwrap_or("");
    // «Родос Айленд (сухопутный корабль)» -> «Родос Айленд»
    let s = match s.find(" (") {
        Some(i) => &s[..i],
        None => s,
    };
    // кавычки вокруг всего названия: «"Сами"» -> «Сами». Внутренние кавычки
    // (`Анна "Истина" Морозова`, `"Розмонтис" Нарцисса`) — часть имени, их не трогаем
    let s = s.trim();
    let quote = |c: char| matches!(c, '"' | '«' | '»' | '“' | '”');
    let inner = s.chars().count() >= 2
        && s.starts_with(quote)
        && s.ends_with(quote)
        && !s.chars().skip(1).take(s.chars().count() - 2).any(quote);
    if inner {
        let mut cs = s.chars();
        cs.next();
        cs.next_back();
        cs.as_str().trim().to_string()
    } else {
        s.to_string()
    }
}

/// Русское и английское название из карточки `template` в викитексте страницы.
pub fn parse_names(kind: &str, template: &str, page: &str, text: &str) -> Option<WikiName> {
    let start = text.find(&format!("{{{{{template}"))?;
    // блок карточки — до первой строки «}}» в начале строки
    let block = &text[start..];
    let end = block.find("\n}}").unwrap_or(block.len());
    let block = &block[..end];
    let ru = field(block, &["имя", "название"])?;
    let en = field(block, &["англ"])?;
    let game_id = field(block, &["внутреннее имя"]).filter(|id| id.starts_with("char_"));
    Some(WikiName { kind: kind.into(), page: page.into(), ru, en, game_id })
}

/// Скачивает названия со всех карточек из [`INFOBOXES`].
pub fn fetch_names(progress: impl Fn(&str, usize)) -> Result<Vec<WikiName>> {
    let mut out = Vec::new();
    for (template, kind) in INFOBOXES {
        let titles = pages_with_template(RU_WIKI_API, &format!("Шаблон:{template}"))?;
        progress(kind, titles.len());
        for (page, text) in wikitexts(RU_WIKI_API, &titles)? {
            if let Some(n) = parse_names(kind, template, &page, &text) {
                out.push(n);
            }
        }
    }
    Ok(out)
}

/// Страница вики с таблицей русских имён (английское имя -> русское), по которой шаблон
/// `{{C|…}}` показывает имена: в ней и те операторы, у кого своей статьи с карточкой нет.
pub const NAME_TABLE: &str = "Module:Character/ru";

/// Строки таблицы `["Aak"] = {name = "Аак"},` -> (английское, русское). Кавычки внутри
/// имён экранированы: `["\"Justice Knight\""]`.
pub fn parse_name_table(lua: &str) -> Vec<(String, String)> {
    // строка в кавычках с начала `s` (после открывающей): текст и остаток после закрывающей
    fn quoted(s: &str) -> Option<(String, &str)> {
        let mut out = String::new();
        let mut chars = s.char_indices();
        while let Some((i, c)) = chars.next() {
            match c {
                '\\' => out.push(chars.next()?.1),
                '"' => return Some((out, &s[i + 1..])),
                c => out.push(c),
            }
        }
        None
    }
    let mut out = Vec::new();
    for line in lua.lines().map(str::trim) {
        let Some(rest) = line.strip_prefix("[\"") else { continue };
        let Some((en, rest)) = quoted(rest) else { continue };
        let Some(at) = rest.find("name = \"") else { continue };
        let Some((ru, _)) = quoted(&rest[at + 8..]) else { continue };
        if !en.is_empty() && !ru.is_empty() {
            out.push((en, ru));
        }
    }
    out
}

/// Скачивает таблицу имён [`NAME_TABLE`]: (английское, русское).
pub fn fetch_name_table() -> Result<Vec<(String, String)>> {
    let pages = wikitexts(RU_WIKI_API, &[NAME_TABLE.to_string()])?;
    let (_, text) = pages.into_iter().next().ok_or_else(|| format!("{NAME_TABLE}: no such page"))?;
    Ok(parse_name_table(&text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_name_table() {
        let lua = "return {\n\t[\"\\\"Justice Knight\\\"\"] = {name = \"\\\"Рыцарь правосудия\\\"\", link = \"Рыцарь правосудия\"},\n\t[\"Aak\"] = {name = \"Аак\"},\n}";
        assert_eq!(
            parse_name_table(lua),
            vec![("\"Justice Knight\"".to_string(), "\"Рыцарь правосудия\"".to_string()), ("Aak".to_string(), "Аак".to_string())]
        );
    }

    #[test]
    fn parses_operator_infobox() {
        let text = "{{Амия}}\n{{Инфобокс оператор\n|редкость = 5star\n|имя                = Амия\n\
                    |англ               = Amiya\n|внутреннее имя     = char_002_amiya\n}}\nтекст";
        let n = parse_names("operator", "Инфобокс оператор", "Амия", text).unwrap();
        assert_eq!((n.ru.as_str(), n.en.as_str()), ("Амия", "Amiya"));
        assert_eq!(n.game_id.as_deref(), Some("char_002_amiya"));
    }

    #[test]
    fn cleans_wiki_markup() {
        assert_eq!(clean_markup(" [[Родос Айленд|Родоса]] "), "Родоса");
        assert_eq!(clean_markup("[[Терра]]"), "Терра");
        assert_eq!(clean_markup("''Rhodes Island'' (landship)"), "Rhodes Island");
        assert_eq!(clean_markup("Кальцит<br>Kal'tsit"), "Кальцит");
        assert_eq!(clean_markup("\"Сами\""), "Сами");
        assert_eq!(clean_markup("«Родос»"), "Родос");
        assert_eq!(clean_markup("Анна \"Истина\" Морозова"), "Анна \"Истина\" Морозова");
        assert_eq!(clean_markup("\"Розмонтис\" Нарцисса"), "\"Розмонтис\" Нарцисса");
    }

    #[test]
    fn missing_fields_give_none() {
        assert!(parse_names("place", "Инфобокс место", "X", "{{Инфобокс место\n|имя = Икс\n}}").is_none());
        assert!(parse_names("place", "Инфобокс место", "X", "нет карточки").is_none());
    }
}

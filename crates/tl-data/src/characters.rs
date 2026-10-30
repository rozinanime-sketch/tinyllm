//! Биографии сюжетных персонажей (NPC) с английской вики (arknights.wiki.gg), уровень
//! доверия 3. В игре досье есть только у операторов и десятка NPC; кто такие Тереза или
//! Талула, какова их роль в сюжете и характер — пересказано на вики. Документ
//! «Character: X» устроен как досье: поля карточки (`[Race] Sarkaz`), `[Profile]` —
//! вступление статьи, дальше разделы (`[Background]`, `[Personality]`, `[Story: Babel]`).

use serde_json::json;

use crate::wiki::{pages_with_template, wikitexts, EN_WIKI_API};
use crate::{Document, Result};

/// Поля карточки `{{Character infobox}}`: (ключ, как назвать в документе).
const FIELDS: &[(&str, &str)] = &[
    ("gender", "Gender"),
    ("race", "Race"),
    ("birthplace", "Place of Birth"),
    ("age", "Age"),
    ("affiliation", "Affiliation"),
    ("rank", "Rank"),
    ("occupation", "Occupation"),
    ("family", "Family"),
    ("status", "Status"),
];

/// Разделы статьи, которые не о персонаже: картинки, мелочи, ссылки.
const SKIP_SECTIONS: &[&str] = &["Gallery", "Trivia", "References", "Navigation", "Other media", "See also", "Notes", "Footnotes"];

const FACTION_FIELDS: &[(&str, &str)] = &[
    ("name", "Name"),
    ("cnname", "Chinese Name"),
    ("type", "Type"),
    ("demonym", "Demonym"),
    ("headofstate", "Head of State"),
    ("leader", "Leader"),
    ("capital", "Capital"),
    ("part", "Part of"),
    ("military", "Military"),
    ("race", "Race"),
    ("language", "Language"),
    ("currency", "Currency"),
    ("status", "Status"),
];

const LOCATION_FIELDS: &[(&str, &str)] = &[
    ("name", "Name"),
    ("cnname", "Chinese Name"),
    ("type", "Type"),
    ("nation", "Nation"),
    ("affiliation", "Affiliation"),
    ("capital", "Capital"),
    ("major_cities", "Major Cities"),
    ("races", "Races"),
    ("government", "Government"),
];

/// Шаблоны, от которых остаётся первый параметр (`{{C|Blaze}}` -> Blaze); остальные убираются.
const KEEP_FIRST: &[&str] = &["c", "character", "op", "operator", "spoiler", "nowrap", "tooltip", "lang", "w", "color", "quote", "s"];

/// Скачивает страницы персонажей с `{{Character infobox}}`: статьи NPC и подстраницы сюжета
/// операторов (`Talulah/Story` — у оператора на основной странице карточка оператора, а
/// биография и роль в сюжете — там). Другие подстраницы (`FrostNova/Enemy`) — нет.
pub fn fetch(progress: impl Fn(usize)) -> Result<Vec<Document>> {
    let titles: Vec<String> = pages_with_template(EN_WIKI_API, "Template:Character infobox")?
        .into_iter()
        .filter(|t| !t.contains('/') || t.ends_with("/Story"))
        .collect();
    progress(titles.len());
    Ok(wikitexts(EN_WIKI_API, &titles)?.into_iter().filter_map(|(page, text)| document(&page, &text)).collect())
}

/// Документ персонажа из викитекста страницы `page` (None — если карточки нет).
pub fn document(page: &str, text: &str) -> Option<Document> {
    let start = text.find("{{Character infobox")?;
    let end = start + template_end(&text[start..])?;
    // без закрывающих «}}»: иначе они прилипнут к последнему полю
    let infobox = &text[start..end - 2];
    // в заголовке — обычное имя (название страницы): в карточке бывает полное или настоящее
    // («Talulah Artorius», у Kal'tsit — «AMa-10»), его — отдельным полем
    let name = page.strip_suffix("/Story").unwrap_or(page).to_string();
    let title = format!("Character: {name}");
    let mut body = format!("{title}\n\n[Basic Info]\n");
    if let Some(full) = field(infobox, "name").filter(|f| *f != name) {
        body.push_str(&format!("[Full Name] {full}\n"));
    }
    for (key, label) in FIELDS {
        if let Some(v) = field(infobox, key) {
            body.push_str(&format!("[{label}] {v}\n"));
        }
    }
    // вступление — до первого раздела, без карточки и шаблонов над ней
    let after = &text[end..];
    let first = after.find("\n==").unwrap_or(after.len());
    let lead = plain(&after[..first]);
    if !lead.is_empty() {
        body.push_str(&format!("[Profile]\n{lead}\n"));
    }
    for (heading, sub, content) in sections(&after[first..]) {
        if SKIP_SECTIONS.contains(&heading.as_str()) {
            continue;
        }
        let content = plain(&content);
        if content.is_empty() {
            continue;
        }
        let label = match sub {
            Some(s) => format!("{heading}: {s}"),
            None => heading,
        };
        body.push_str(&format!("[{label}]\n{content}\n"));
    }
    Some(Document {
        collection: "arknights".into(),
        source: "wiki-en".into(),
        external_id: format!("wiki-en:character:{page}"),
        title,
        url: Some(format!("https://arknights.wiki.gg/wiki/{}", page.replace(' ', "_"))),
        canon: true,
        lang: "en".into(),
        metadata: json!({ "kind": "character", "name": name, "page": page, "trust": crate::trust::WIKI }),
        body: body.trim_end().to_string(),
    })
}

/// Документ фракции, страны или локации из викитекста страницы `page`.
pub fn lore_document(page: &str, text: &str) -> Option<Document> {
    let (infobox_tag, fields, kind): (&str, &[(&str, &str)], &str) = if text.contains("{{Faction infobox") {
        ("{{Faction infobox", FACTION_FIELDS, "faction")
    } else if text.contains("{{Location infobox") {
        ("{{Location infobox", LOCATION_FIELDS, "location")
    } else {
        return None;
    };

    let start = text.find(infobox_tag)?;
    let end = start + template_end(&text[start..])?;
    let infobox = &text[start..end - 2];
    let name = page.strip_suffix("/Lore").unwrap_or(page).to_string();
    let title = format!("Lore: {name}");
    let mut body = format!("{title}\n\n[Basic Info]\n");

    for (key, label) in fields {
        if let Some(v) = field(infobox, key) {
            body.push_str(&format!("[{label}] {v}\n"));
        }
    }

    let after = &text[end..];
    let first = after.find("\n==").unwrap_or(after.len());
    let lead = plain(&after[..first]);
    if !lead.is_empty() {
        body.push_str(&format!("[Overview]\n{lead}\n"));
    }

    for (heading, sub, content) in sections(&after[first..]) {
        if SKIP_SECTIONS.contains(&heading.as_str()) {
            continue;
        }
        let content = plain(&content);
        if content.is_empty() {
            continue;
        }
        let label = match sub {
            Some(s) => format!("{heading}: {s}"),
            None => heading,
        };
        body.push_str(&format!("[{label}]\n{content}\n"));
    }

    Some(Document {
        collection: "arknights".into(),
        source: "wiki-en".into(),
        external_id: format!("wiki-en:lore:{page}"),
        title,
        url: Some(format!("https://arknights.wiki.gg/wiki/{}", page.replace(' ', "_"))),
        canon: true,
        lang: "en".into(),
        metadata: json!({ "kind": kind, "name": name, "page": page, "trust": crate::trust::WIKI }),
        body: body.trim_end().to_string(),
    })
}

/// Скачивает статьи фракций и локаций с английской вики.
pub fn fetch_world_lore(progress: impl Fn(&str, usize)) -> Result<Vec<Document>> {
    let factions = pages_with_template(EN_WIKI_API, "Template:Faction infobox")?;
    progress("factions", factions.len());
    let locations = pages_with_template(EN_WIKI_API, "Template:Location infobox")?;
    progress("locations", locations.len());

    let mut all_titles: Vec<String> = factions
        .into_iter()
        .chain(locations)
        .filter(|t| !t.contains('/') || t.ends_with("/Lore"))
        .collect();
    all_titles.sort();
    all_titles.dedup();

    Ok(wikitexts(EN_WIKI_API, &all_titles)?
        .into_iter()
        .filter_map(|(page, text)| lore_document(&page, &text))
        .collect())
}

/// Длина шаблона, который начинается в начале `s` (`{{…}}` с вложенными), или None.
fn template_end(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let b = s.as_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        if &b[i..i + 2] == b"{{" {
            depth += 1;
            i += 2;
        } else if &b[i..i + 2] == b"}}" {
            depth = depth.checked_sub(1)?;
            i += 2;
            if depth == 0 {
                return Some(i);
            }
        } else {
            i += 1;
        }
    }
    None
}

/// Значение поля `|key = …` карточки (может занимать несколько строк — списком `*`), чистым текстом;
/// пункты списка — через «; ».
fn field(infobox: &str, key: &str) -> Option<String> {
    let mut lines = infobox.lines();
    let mut value = String::new();
    let mut found = false;
    for line in lines.by_ref() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('|') {
            if found {
                break; // следующее поле
            }
            if let Some((k, v)) = rest.split_once('=') {
                if k.trim() == key {
                    found = true;
                    value.push_str(v.trim());
                }
            }
        } else if found {
            value.push('\n');
            value.push_str(t);
        }
    }
    if !found {
        return None;
    }
    let items: Vec<String> = plain(&value).lines().map(|l| l.trim_start_matches(['*', ' ']).trim().to_string()).filter(|l| !l.is_empty()).collect();
    let v = items.join("; ");
    (!v.is_empty()).then_some(v)
}

/// Разделы `==X==` и подразделы `===Y===`: (раздел, подраздел, текст). Текст раздела до первого
/// подраздела — с подразделом None.
fn sections(text: &str) -> Vec<(String, Option<String>, String)> {
    let mut out: Vec<(String, Option<String>, String)> = Vec::new();
    let mut heading: Option<String> = None;
    for line in text.lines() {
        let t = line.trim();
        let level = t.chars().take_while(|&c| c == '=').count();
        if level >= 2 && t.ends_with('=') && t.len() > 2 * level {
            let name = plain(t.trim_matches('=').trim());
            if level == 2 {
                heading = Some(name.clone());
                out.push((name, None, String::new()));
            } else if let Some(h) = &heading {
                out.push((h.clone(), Some(name), String::new()));
            }
            continue;
        }
        if let Some(last) = out.last_mut() {
            last.2.push_str(line);
            last.2.push('\n');
        }
    }
    out
}

/// Викитекст -> обычный текст: без ссылок-примечаний, картинок, таблиц и служебных шаблонов;
/// `[[Babel (event)|Babel]]` -> Babel, `{{C|Blaze}}` -> Blaze, `'''жирный'''` -> жирный.
pub fn plain(s: &str) -> String {
    let mut s = strip_between(s, "<!--", "-->");
    s = strip_refs(&s);
    s = strip_between(&s, "{|", "|}"); // таблицы
    // ссылки — изнутри наружу (подпись картинки может содержать ссылку); до шаблонов: «|»
    // ссылки внутри шаблона не должен делить его параметры
    while let Some(b) = s.find("]]") {
        let Some(a) = s[..b].rfind("[[") else { break };
        let inner = &s[a + 2..b];
        let lower = inner.to_lowercase();
        let shown = if lower.starts_with("file:") || lower.starts_with("image:") || lower.starts_with("category:") {
            String::new()
        } else {
            inner.rsplit('|').next().unwrap_or(inner).to_string()
        };
        s.replace_range(a..b + 2, &shown);
    }
    // шаблоны — тоже изнутри наружу: у вложенного сначала остаётся текст
    while let Some(b) = s.find("}}") {
        let Some(a) = s[..b].rfind("{{") else { break };
        let inner = &s[a + 2..b];
        let mut parts = inner.split('|');
        let name = parts.next().unwrap_or("").trim().to_lowercase();
        let positional: Vec<&str> = parts.filter(|p| !p.contains('=')).collect();
        let keep = if KEEP_FIRST.contains(&name.as_str()) { positional.first().copied().unwrap_or("").to_string() } else { String::new() };
        let keep = if name == "quote" && !keep.is_empty() { format!("\"{}\"", keep.trim()) } else { keep };
        s.replace_range(a..b + 2, &keep);
    }
    let s = s
        .replace("'''", "")
        .replace("''", "")
        .replace("&ndash;", "–")
        .replace("&mdash;", "—")
        .replace("&nbsp;", " ")
        .replace("&amp;", "&");
    let s = s.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n");
    let s = strip_tags(&s);
    // пустые строки и лишние пробелы
    s.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

/// Убирает всё от `open` до `close` включительно.
fn strip_between(s: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(a) = rest.find(open) {
        out.push_str(&rest[..a]);
        match rest[a..].find(close) {
            Some(b) => rest = &rest[a + b + close.len()..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Примечания `<ref …>…</ref>` и `<ref … />`.
fn strip_refs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(a) = rest.find("<ref") {
        out.push_str(&rest[..a]);
        let tail = &rest[a..];
        let open_end = tail.find('>').map_or(tail.len(), |i| i + 1);
        if tail[..open_end].ends_with("/>") {
            rest = &tail[open_end..];
        } else {
            rest = match tail.find("</ref>") {
                Some(b) => &tail[b + 6..],
                None => "",
            };
        }
    }
    out.push_str(rest);
    out
}

/// Остальные HTML-теги (`<small>`, `<span …>`): сами теги убираются, текст остаётся.
fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        match c {
            // тег — только «<» перед буквой или «/», чтобы не съесть «a < b»
            '<' if chars.get(i + 1).is_some_and(|n| n.is_ascii_alphabetic() || *n == '/') => in_tag = true,
            '>' if in_tag => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: &str = "{{NPC tab}}\n{{Major spoilers|position=article}}\n{{Character infobox\n|name = Theresa\n|race = [[Sarkaz]]\n|birthplace = [[Kazdel]]\n|affiliation = \n*[[Military Commission of Kazdel]] (formerly)\n*[[Babel]] (original chairwoman)\n|family = \n*[[Theresis]] (brother)\n*[[Amiya]] (adoptive daughter)\n|status = Deceased}}\n{{Quote|Not every meeting has a beautiful ending.|[[14-1]]}}\n'''Theresa''' is an [[NPC]] in ''[[Arknights]]''.<ref>[[BB-8/Story|BB-8]]</ref>\n\n==Background==\n[[File:Her.png|thumb|left|Two [[twins]]]]\nTheresa was the previous \"King of [[Sarkaz]]\" of {{C|Kazdel}}.\n==Story==\n===Babel===\nShe led [[Babel (event)|Babel]].\n==Gallery==\npictures\n";

    #[test]
    fn builds_a_character_document() {
        let d = document("Theresa", PAGE).unwrap();
        assert_eq!(d.title, "Character: Theresa");
        assert_eq!(d.metadata["trust"], 3);
        let body = d.body;
        assert!(body.contains("[Race] Sarkaz\n"), "{body}");
        assert!(body.contains("[Affiliation] Military Commission of Kazdel (formerly); Babel (original chairwoman)\n"), "{body}");
        assert!(body.contains("[Family] Theresis (brother); Amiya (adoptive daughter)\n"), "{body}");
        assert!(body.contains("[Profile]\n\"Not every meeting has a beautiful ending.\"\nTheresa is an NPC in Arknights.\n"), "{body}");
        assert!(body.contains("[Background]\nTheresa was the previous \"King of Sarkaz\" of Kazdel.\n"), "{body}");
        assert!(body.contains("[Story: Babel]\nShe led Babel."), "{body}");
        assert!(!body.contains("Gallery") && !body.contains("pictures") && !body.contains("BB-8") && !body.contains("twins"), "{body}");
        assert!(body.contains("[Status] Deceased\n"), "closing braces stick to the last field: {body}");
    }

    #[test]
    fn plain_keeps_text_of_nested_markup() {
        assert_eq!(plain("{{Spoiler|(died in [[Episode 14|Ep 14]])}} ok &ndash; <small>x</small>"), "(died in Ep 14) ok – x");
        assert_eq!(plain("a < b"), "a < b");
    }
}

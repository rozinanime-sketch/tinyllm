//! Разбор сюжетных скриптов Arknights в обычный текст.
//!
//! Скрипт — это строки вида `[name="Amiya"]  Doctor...` вперемешку со служебными
//! командами (`[Background(...)]`, `[PlaySound(...)]`, ...). Оставляем только то,
//! что читает игрок: реплики, повествование, субтитры и варианты ответов Доктора.

/// Как в игре подставляется ник игрока.
const PLAYER: &str = "Doctor";

pub fn script_to_text(src: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for raw in src.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some(rest) = line.strip_prefix('[') else {
            push(&mut out, None, line);
            continue;
        };
        let Some((cmd, after)) = split_command(rest) else {
            continue;
        };
        let head_end = cmd.find(['(', '=']).unwrap_or(cmd.len());
        let head = cmd[..head_end].trim().to_ascii_lowercase();
        let args = if head == "name" { cmd } else { inside_parens(cmd) };
        let params = parse_params(args);
        let get = |k: &str| params.iter().find(|(key, _)| key == k).map(|(_, v)| v.as_str());

        match head.as_str() {
            "name" | "multiline" => push(&mut out, get("name"), after),
            "subtitle" | "sticker" | "narration" => {
                push(&mut out, None, get("text").unwrap_or(after));
            }
            "decision" => {
                if let Some(opts) = get("options") {
                    let opts: Vec<&str> = opts.split(';').map(str::trim).collect();
                    push(&mut out, Some(PLAYER), &opts.join(" / "));
                }
            }
            _ => {}
        }
    }
    out.join("\n")
}

/// Добавляет реплику `Говорящий: текст` или просто текст, если говорящего нет.
fn push(out: &mut Vec<String>, speaker: Option<&str>, text: &str) {
    let text = clean(text);
    // строки без букв и цифр («=», «]», «————») ничего не несут
    if !text.chars().any(char::is_alphanumeric) {
        return;
    }
    match speaker.map(clean).filter(|s| !s.is_empty()) {
        Some(s) => out.push(format!("{s}: {text}")),
        None => out.push(text),
    }
}

/// Убирает разметку (`<i>`, `<color=#fff>`), подставляет ник игрока, схлопывает пробелы.
pub fn clean(s: &str) -> String {
    let s = s.replace("{@nickname}", PLAYER).replace("\\n", " ");
    let mut text = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(i) = rest.find('<') {
        text.push_str(&rest[..i]);
        let tail = &rest[i..];
        match tail.find('>') {
            Some(j) if j <= 24 && is_tag(&tail[1..j]) => rest = &tail[j + 1..],
            _ => {
                text.push('<');
                rest = &tail[1..];
            }
        }
    }
    text.push_str(rest);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Тег разметки Unity: `i`, `/i`, `color=#ff0000`, `p=2`, `/` — и самой игры: `@lv.item`,
/// `$ba.stun` (подсветка терминов в описаниях этапов и врагов). Пробелов внутри не бывает.
fn is_tag(inner: &str) -> bool {
    inner.starts_with(|c: char| c.is_ascii_alphabetic() || "/@$".contains(c))
        && inner.chars().all(|c| c.is_ascii_alphanumeric() || "/=#._@$".contains(c))
}

/// `name="X"] текст` -> (`name="X"`, `текст`). Скобка внутри кавычек не считается концом.
fn split_command(s: &str) -> Option<(&str, &str)> {
    let mut quote: Option<char> = None;
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(c),
            (None, ']') => return Some((&s[..i], &s[i + 1..])),
            _ => {}
        }
    }
    None
}

fn inside_parens(cmd: &str) -> &str {
    match (cmd.find('('), cmd.rfind(')')) {
        (Some(a), Some(b)) if a < b => &cmd[a + 1..b],
        _ => "",
    }
}

/// `key="v", k2 = 'v2', k3=1.5` -> [(key, v), (k2, v2), (k3, 1.5)]. Ключи в нижнем регистре.
pub fn parse_params(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut chars = s.chars().peekable();
    loop {
        while chars.next_if(|c| c.is_whitespace() || *c == ',').is_some() {}
        let key: String = chars.by_ref().take_while(|&c| c != '=').collect();
        if key.trim().is_empty() {
            return out;
        }
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        let value: String = match chars.peek() {
            Some(&q) if q == '"' || q == '\'' => {
                chars.next();
                chars.by_ref().take_while(|&c| c != q).collect()
            }
            _ => chars.by_ref().take_while(|&c| c != ',').collect::<String>().trim().to_string(),
        };
        out.push((key.trim().to_ascii_lowercase(), value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dialogue_and_noise() {
        let src = r#"
[HEADER(key="title_test", is_skippable=true)]09-beg
[Background(image="bg_cher_1",x=0, y=20)]
[name="Dobermann"]  How could this be...
[name= "Zima"]  Okay.
[name='Magallan']Did you see <i>that</i>, {@nickname}?
[multiline(name="Amiya",end=true)] If I recall correctly, Doctor.
[delay(time=0.7)]]
Those who were robbed of their identity.
————
[Subtitle(text="Nightfall.", x=300, y=370, alignment="center")]
[subtitle]
[Decision(options="Why?;...;I see.", values="1;2;3")]
"#;
        let expected = "\
Dobermann: How could this be...
Zima: Okay.
Magallan: Did you see that, Doctor?
Amiya: If I recall correctly, Doctor.
Those who were robbed of their identity.
Nightfall.
Doctor: Why? / ... / I see.";
        assert_eq!(script_to_text(src), expected);
    }

    #[test]
    fn params_with_quotes_and_bare_values() {
        let p = parse_params(r#"text="a, b", X = 'c]d', size=24"#);
        assert_eq!(
            p,
            vec![
                ("text".into(), "a, b".into()),
                ("x".into(), "c]d".into()),
                ("size".into(), "24".into()),
            ]
        );
    }

    #[test]
    fn clean_keeps_real_angle_brackets() {
        assert_eq!(clean("<color=#ff0000>Run</color>  now"), "Run now");
        assert_eq!(clean("a < b and b > c"), "a < b and b > c");
    }
}

//! Русские названия в вопросе -> английские, как в текстах игры:
//! «Какая раса у Амии?» -> «Какая раса у Amiya?».
//!
//! Словарь берётся из таблицы `aliases` (`tl-data aliases`). Имена склоняются, поэтому
//! сравниваются основы слов: «Амия», «Амии», «Амию», «Амией» -> «ами».
//!
//! Китайские названия (`tl-data aliases-cn`, по игровым id) не склоняются, но и пробелов между
//! словами нет: ищется самое длинное совпадение подряд, а английское имя отделяется пробелами
//! («夜刀是什么种族？» -> «Yato 是什么种族？»), иначе оно слиплось бы с иероглифами.

/// Падежные окончания существительных и прилагательных («Чэнь Праздничная» -> «Праздничной»),
/// от длинных к коротким.
const ENDINGS: &[&str] = &[
    "иями", "ями", "ами", "ией", "ого", "его", "ому", "ему", "ыми", "ими", "ая", "яя", "ую", "юю", "ое", "ее", "ые",
    "ие", "ых", "их", "ый", "ий", "ей", "ой", "ом", "ем", "ою", "ею", "ах", "ях", "ам", "ям", "ов", "ев", "ию", "ия",
    "ии", "ью", "а", "я", "ы", "и", "е", "у", "ю", "ь", "й",
];

/// Основа слова: нижний регистр, ё -> е, э -> е, без падежного окончания (остаётся не меньше 3 букв).
pub fn stem(word: &str) -> String {
    let w = word.to_lowercase().replace(['ё', 'э'], "е");
    for e in ENDINGS {
        if let Some(base) = w.strip_suffix(e) {
            if base.chars().count() >= 3 {
                return base.to_string();
            }
        }
    }
    w
}

fn is_cyrillic(s: &str) -> bool {
    s.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

/// Иероглиф (CJK) или китайская пунктуация.
pub fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3000}'..='\u{303F}' | '\u{3400}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '\u{FF00}'..='\u{FFEF}')
}

/// Китайское название из одного иероглифа — обычно и обычное слово (炎 — «жаркий», а не
/// только фракция Yan): такие не заменяем.
const MIN_CJK_CHARS: usize = 2;

/// Слова текста с их границами в байтах.
fn words(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, text.len()));
    }
    out
}

pub struct Names {
    /// (основы слов русского названия, английское название); длинные названия первыми.
    entries: Vec<(Vec<String>, String)>,
    /// (китайское название, английское); длинные первыми.
    cjk: Vec<(String, String)>,
}

impl Names {
    /// `pairs` — (русское, английское). Нерусские названия пропускаются.
    pub fn new(pairs: impl IntoIterator<Item = (String, String)>) -> Names {
        let pairs: Vec<(String, String)> = pairs.into_iter().collect();
        let mut cjk: Vec<(String, String)> = pairs
            .iter()
            .filter(|(zh, _)| zh.chars().any(is_cjk) && zh.chars().count() >= MIN_CJK_CHARS)
            .cloned()
            .collect();
        cjk.sort_by_key(|(zh, _)| std::cmp::Reverse(zh.chars().count()));
        let mut entries: Vec<(Vec<String>, String)> = pairs
            .into_iter()
            .filter(|(alias, en)| (is_cyrillic(alias) || alias.to_lowercase() != en.to_lowercase()) && !alias.chars().any(is_cjk))
            .map(|(alias, en)| (words(&alias).iter().map(|&(a, b)| stem(&alias[a..b])).collect(), en))
            .filter(|(stems, _): &(Vec<String>, String)| !stems.is_empty())
            .collect();
        entries.sort_by_key(|(stems, _)| std::cmp::Reverse(stems.len()));
        Names { entries, cjk }
    }

    pub fn len(&self) -> usize {
        self.entries.len() + self.cjk.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.cjk.is_empty()
    }

    /// Китайские названия -> английские: самое длинное совпадение с каждого места.
    fn normalize_cjk(&self, text: &str) -> String {
        if !text.chars().any(is_cjk) {
            return text.to_string();
        }
        let mut out = String::new();
        let mut i = 0;
        while i < text.len() {
            let rest = &text[i..];
            match self.cjk.iter().find(|(zh, _)| rest.starts_with(zh.as_str())) {
                Some((zh, en)) => {
                    // пробел — только между английским и иероглифом/буквой
                    // (у иероглифа is_alphanumeric — да, у китайской пунктуации «？» — нет)
                    let joins = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
                    if joins(out.chars().next_back()) {
                        out.push(' ');
                    }
                    out.push_str(en);
                    i += zh.len();
                    if joins(text[i..].chars().next()) {
                        out.push(' ');
                    }
                }
                None => {
                    let c = rest.chars().next().unwrap();
                    out.push(c);
                    i += c.len_utf8();
                }
            }
        }
        out
    }

    /// Заменяет русские и китайские названия в тексте английскими. Остальной текст не трогает.
    pub fn normalize(&self, text: &str) -> String {
        let text = &self.normalize_cjk(text);
        let ws = words(text);
        let stems: Vec<String> = ws.iter().map(|&(a, b)| stem(&text[a..b])).collect();
        let mut out = String::new();
        let mut copied = 0; // до какого байта текст уже перенесён в out
        let mut i = 0;
        while i < ws.len() {
            let found = self.entries.iter().find(|(alias, _)| {
                i + alias.len() <= ws.len() && stems[i..i + alias.len()] == alias[..]
            });
            match found {
                Some((alias, en)) => {
                    out.push_str(&text[copied..ws[i].0]);
                    out.push_str(en);
                    copied = ws[i + alias.len() - 1].1;
                    i += alias.len();
                }
                None => i += 1,
            }
        }
        out.push_str(&text[copied..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Names {
        Names::new(
            [
                ("Амия", "Amiya"),
                ("Кальцит", "Kal'tsit"),
                ("Тереза", "Theresa"),
                ("Терезис", "Theresis"),
                ("Родос Айленд", "Rhodes Island"),
                ("Чэнь", "Ch'en"),
                ("Чэнь Праздничная", "Ch'en the Holungday"),
                ("Mon3tr", "Mon3tr"),
            ]
            .map(|(a, b)| (a.to_string(), b.to_string())),
        )
    }

    #[test]
    fn chinese_names_get_spaces_but_not_before_punctuation() {
        let n = Names::new(
            [("夜刀", "Yato"), ("阿米娅", "Amiya"), ("罗德岛", "Rhodes Island"), ("炎", "Yan")].map(|(a, b)| (a.to_string(), b.to_string())),
        );
        assert_eq!(n.normalize("夜刀是什么种族？"), "Yato 是什么种族？");
        assert_eq!(n.normalize("阿米娅和罗德岛"), "Amiya 和 Rhodes Island");
        // один иероглиф — не заменяем: 炎热 — «жаркий»
        assert_eq!(n.normalize("炎热的天气"), "炎热的天气");
        assert_eq!(n.normalize("Какая раса у Амии?"), "Какая раса у Амии?");
    }

    #[test]
    fn stems_ignore_case_endings() {
        for w in ["Амия", "Амии", "Амию", "Амией"] {
            assert_eq!(stem(w), "ами", "{w}");
        }
        assert_eq!(stem("Терезой"), stem("Тереза"));
        assert_ne!(stem("Терезиса"), stem("Тереза"));
        assert_eq!(stem("Кальцитом"), "кальцит");
    }

    #[test]
    fn replaces_names_in_any_case() {
        let n = names();
        assert_eq!(n.normalize("Какая раса у Амии?"), "Какая раса у Amiya?");
        assert_eq!(n.normalize("Что Кальцит говорила Терезе?"), "Что Kal'tsit говорила Theresa?");
        assert_eq!(n.normalize("Кто такой Терезис"), "Кто такой Theresis");
        assert_eq!(n.normalize("Кто основал Родос Айленд?"), "Кто основал Rhodes Island?");
        // длинное название важнее короткого
        assert_eq!(n.normalize("Рост Чэнь Праздничной"), "Рост Ch'en the Holungday");
        assert_eq!(n.normalize("Рост Чэнь"), "Рост Ch'en");
        assert_eq!(n.normalize("Рост Чень"), "Рост Ch'en");
        // нерусские названия и обычные слова не трогаются
        assert_eq!(n.normalize("What is Amiya's race?"), "What is Amiya's race?");
        assert_eq!(n.normalize("Расскажи про амиловый спирт"), "Расскажи про амиловый спирт");

        let n2 = Names::new([("Лето", "Leto"), ("Сильверэш", "SilverAsh")].map(|(a, b)| (a.to_string(), b.to_string())));
        assert_eq!(n2.normalize("Сколько лет боевого опыта у Сильверэша?"), "Сколько лет боевого опыта у SilverAsh?");
    }
}

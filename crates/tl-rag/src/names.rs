//! Русские названия в вопросе -> английские, как в текстах игры:
//! «Какая раса у Амии?» -> «Какая раса у Amiya?».
//!
//! Словарь берётся из таблицы `aliases` (`tl-data aliases`). Имена склоняются, поэтому
//! сравниваются основы слов: «Амия», «Амии», «Амию», «Амией» -> «ами».

/// Падежные окончания существительных и прилагательных («Чэнь Праздничная» -> «Праздничной»),
/// от длинных к коротким.
const ENDINGS: &[&str] = &[
    "иями", "ями", "ами", "ией", "ого", "его", "ому", "ему", "ыми", "ими", "ая", "яя", "ую", "юю", "ое", "ее", "ые",
    "ие", "ых", "их", "ый", "ий", "ей", "ой", "ом", "ем", "ою", "ею", "ах", "ях", "ам", "ям", "ов", "ев", "ию", "ия",
    "ии", "ью", "а", "я", "ы", "и", "е", "у", "ю", "о", "ь", "й",
];

/// Основа слова: нижний регистр, ё -> е, без падежного окончания (остаётся не меньше 3 букв).
pub fn stem(word: &str) -> String {
    let w = word.to_lowercase().replace('ё', "е");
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
}

impl Names {
    /// `pairs` — (русское, английское). Нерусские названия пропускаются.
    pub fn new(pairs: impl IntoIterator<Item = (String, String)>) -> Names {
        let mut entries: Vec<(Vec<String>, String)> = pairs
            .into_iter()
            .filter(|(ru, _)| is_cyrillic(ru))
            .map(|(ru, en)| (words(&ru).iter().map(|&(a, b)| stem(&ru[a..b])).collect(), en))
            .filter(|(stems, _): &(Vec<String>, String)| !stems.is_empty())
            .collect();
        entries.sort_by_key(|(stems, _)| std::cmp::Reverse(stems.len()));
        Names { entries }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Заменяет русские названия в тексте английскими. Остальной текст не трогает.
    pub fn normalize(&self, text: &str) -> String {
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
        // нерусские названия и обычные слова не трогаются
        assert_eq!(n.normalize("What is Amiya's race?"), "What is Amiya's race?");
        assert_eq!(n.normalize("Расскажи про амиловый спирт"), "Расскажи про амиловый спирт");
    }
}

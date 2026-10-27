//! Слова для поиска: разбор текста, стоп-слова и стемминг английского (Porter2, он же
//! Snowball English — тот же алгоритм, что у `to_tsvector('english')` в Postgres).
//!
//! «Operators», «operator» и «operating» дают одну основу «oper», поэтому вопрос
//! «Who operates…?» находит текст про операторов. Служебные слова («the», «what») не
//! индексируются: они есть почти везде и только шумят.

/// Стоп-слова английского (список Snowball, как в Postgres).
const STOP: &[&str] = &[
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
];

/// Основы слов текста в порядке появления, с повторами (их число — частота слова).
///
/// Слово — буквы и цифры подряд; апостроф разделяет («Kal'tsit» → «kal», «tsit»).
/// Слова через дефис дают и целое, и части: «Sui-Xiang» → «sui-xiang», «sui», «xiang».
pub fn terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_alphanumeric() {
            i += 1;
            continue;
        }
        // слово с дефисами: части через одиночный «-» между буквами/цифрами
        let mut parts = Vec::new();
        let mut start = i;
        loop {
            while i < chars.len() && chars[i].is_alphanumeric() {
                i += 1;
            }
            parts.push(chars[start..i].iter().collect::<String>().to_lowercase());
            if i + 1 < chars.len() && chars[i] == '-' && chars[i + 1].is_alphanumeric() {
                i += 1;
                start = i;
            } else {
                break;
            }
        }
        if parts.len() > 1 {
            out.push(parts.join("-"));
        }
        for p in parts {
            if !STOP.contains(&p.as_str()) {
                out.push(stem(&p));
            }
        }
    }
    out
}

fn is_vowel(c: u8) -> bool {
    matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// Основа английского слова (в нижнем регистре). Слова не из латинских букв не меняются.
pub fn stem(word: &str) -> String {
    if word.len() <= 2 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return word.to_string();
    }
    if let Some(s) = exception1(word) {
        return s.to_string();
    }
    let mut w: Vec<u8> = word.bytes().collect();
    // y в начале и после гласной — согласная: помечаем «Y»
    for i in 0..w.len() {
        if w[i] == b'y' && (i == 0 || is_vowel(w[i - 1])) {
            w[i] = b'Y';
        }
    }
    let (r1, r2) = regions(&w);
    let mut s = Stemmer { w, r1, r2 };
    s.step1a();
    let after1a = String::from_utf8(s.w.clone()).unwrap();
    if ["inning", "outing", "canning", "herring", "earring", "proceed", "exceed", "succeed"].contains(&after1a.as_str()) {
        return after1a;
    }
    s.step1b();
    s.step1c();
    s.step2();
    s.step3();
    s.step4();
    s.step5();
    s.w.iter().map(|&c| if c == b'Y' { 'y' } else { c as char }).collect()
}

fn exception1(w: &str) -> Option<&'static str> {
    Some(match w {
        "skis" => "ski",
        "skies" => "sky",
        "dying" => "die",
        "lying" => "lie",
        "tying" => "tie",
        "idly" => "idl",
        "gently" => "gentl",
        "ugly" => "ugli",
        "early" => "earli",
        "only" => "onli",
        "singly" => "singl",
        "sky" => "sky",
        "news" => "news",
        "howe" => "howe",
        "atlas" => "atlas",
        "cosmos" => "cosmos",
        "bias" => "bias",
        "andes" => "andes",
        _ => return None,
    })
}

/// R1 — после первой согласной, идущей за гласной; R2 — то же внутри R1.
fn regions(w: &[u8]) -> (usize, usize) {
    let after = |from: usize| {
        (from + 1..w.len()).find(|&i| !is_vowel(w[i]) && is_vowel(w[i - 1])).map_or(w.len(), |i| i + 1)
    };
    let r1 = ["gener", "commun", "arsen"]
        .iter()
        .find(|p| w.starts_with(p.as_bytes()))
        .map_or_else(|| after(0), |p| p.len());
    let r2 = if r1 >= w.len() { w.len() } else { after(r1) };
    (r1, r2)
}

struct Stemmer {
    w: Vec<u8>,
    r1: usize,
    r2: usize,
}

impl Stemmer {
    fn ends(&self, s: &str) -> bool {
        self.w.ends_with(s.as_bytes())
    }

    /// Самый длинный из `list`, на который кончается слово.
    fn longest<'a>(&self, list: &[&'a str]) -> Option<&'a str> {
        list.iter().filter(|s| self.ends(s)).max_by_key(|s| s.len()).copied()
    }

    fn in_r1(&self, suffix: &str) -> bool {
        self.w.len() - suffix.len() >= self.r1
    }

    fn in_r2(&self, suffix: &str) -> bool {
        self.w.len() - suffix.len() >= self.r2
    }

    fn replace(&mut self, suffix: &str, by: &str) {
        self.w.truncate(self.w.len() - suffix.len());
        self.w.extend_from_slice(by.as_bytes());
    }

    fn has_vowel(&self, end: usize) -> bool {
        self.w[..end].iter().any(|&c| is_vowel(c))
    }

    /// Короткий слог в конце `w[..end]`: согласная-гласная-согласная (последняя не w, x, Y)
    /// или гласная-согласная в самом начале слова.
    fn short_syllable_at(&self, end: usize) -> bool {
        let w = &self.w[..end];
        let n = w.len();
        if n >= 3 {
            !is_vowel(w[n - 3]) && is_vowel(w[n - 2]) && !is_vowel(w[n - 1]) && !matches!(w[n - 1], b'w' | b'x' | b'Y')
        } else {
            n == 2 && is_vowel(w[0]) && !is_vowel(w[1])
        }
    }

    fn is_short(&self) -> bool {
        self.r1 >= self.w.len() && self.short_syllable_at(self.w.len())
    }

    fn step1a(&mut self) {
        match self.longest(&["sses", "ied", "ies", "us", "ss", "s"]) {
            Some("sses") => self.replace("sses", "ss"),
            Some(suf @ ("ied" | "ies")) => {
                let by = if self.w.len() > 4 { "i" } else { "ie" };
                self.replace(suf, by);
            }
            Some("s") => {
                // удаляем, если до предпоследней буквы есть гласная: gaps → gap, но gas, this — нет
                let n = self.w.len();
                if n >= 2 && self.has_vowel(n - 2) {
                    self.w.pop();
                }
            }
            _ => {}
        }
    }

    fn step1b(&mut self) {
        match self.longest(&["eed", "eedly", "ed", "edly", "ing", "ingly"]) {
            Some(suf @ ("eed" | "eedly")) => {
                if self.in_r1(suf) {
                    self.replace(suf, "ee");
                }
            }
            Some(suf) => {
                let end = self.w.len() - suf.len();
                if self.has_vowel(end) {
                    self.w.truncate(end);
                    if self.ends("at") || self.ends("bl") || self.ends("iz") {
                        self.w.push(b'e');
                    } else if ["bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt"].iter().any(|d| self.ends(d)) {
                        self.w.pop();
                    } else if self.is_short() {
                        self.w.push(b'e');
                    }
                }
            }
            None => {}
        }
    }

    fn step1c(&mut self) {
        let n = self.w.len();
        if n > 2 && matches!(self.w[n - 1], b'y' | b'Y') && !is_vowel(self.w[n - 2]) {
            self.w[n - 1] = b'i';
        }
    }

    fn step2(&mut self) {
        const RULES: &[(&str, &str)] = &[
            ("tional", "tion"),
            ("enci", "ence"),
            ("anci", "ance"),
            ("abli", "able"),
            ("entli", "ent"),
            ("izer", "ize"),
            ("ization", "ize"),
            ("ational", "ate"),
            ("ation", "ate"),
            ("ator", "ate"),
            ("alism", "al"),
            ("aliti", "al"),
            ("alli", "al"),
            ("fulness", "ful"),
            ("ousli", "ous"),
            ("ousness", "ous"),
            ("iveness", "ive"),
            ("iviti", "ive"),
            ("biliti", "ble"),
            ("bli", "ble"),
            ("ogi", "og"),
            ("fulli", "ful"),
            ("lessli", "less"),
            ("li", ""),
        ];
        let suffixes: Vec<&str> = RULES.iter().map(|r| r.0).collect();
        let Some(suf) = self.longest(&suffixes) else { return };
        if !self.in_r1(suf) {
            return;
        }
        let by = RULES.iter().find(|r| r.0 == suf).unwrap().1;
        let before = self.w.len().checked_sub(suf.len() + 1).map(|i| self.w[i]);
        match suf {
            "ogi" if before != Some(b'l') => {}
            "li" if !before.is_some_and(|c| b"cdeghkmnrt".contains(&c)) => {}
            _ => self.replace(suf, by),
        }
    }

    fn step3(&mut self) {
        const RULES: &[(&str, &str)] = &[
            ("tional", "tion"),
            ("ational", "ate"),
            ("alize", "al"),
            ("icate", "ic"),
            ("iciti", "ic"),
            ("ical", "ic"),
            ("ful", ""),
            ("ness", ""),
            ("ative", ""),
        ];
        let suffixes: Vec<&str> = RULES.iter().map(|r| r.0).collect();
        let Some(suf) = self.longest(&suffixes) else { return };
        if !self.in_r1(suf) || (suf == "ative" && !self.in_r2(suf)) {
            return;
        }
        let by = RULES.iter().find(|r| r.0 == suf).unwrap().1;
        self.replace(suf, by);
    }

    fn step4(&mut self) {
        let list = [
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ism", "ate", "iti", "ous",
            "ive", "ize", "ion",
        ];
        let Some(suf) = self.longest(&list) else { return };
        if !self.in_r2(suf) {
            return;
        }
        if suf == "ion" {
            let n = self.w.len() - 3;
            if n == 0 || !matches!(self.w[n - 1], b's' | b't') {
                return;
            }
        }
        self.replace(suf, "");
    }

    fn step5(&mut self) {
        let n = self.w.len();
        if self.ends("e") {
            if self.in_r2("e") || (self.in_r1("e") && !self.short_syllable_at(n - 1)) {
                self.w.pop();
            }
        } else if self.ends("l") && self.in_r2("l") && n >= 2 && self.w[n - 2] == b'l' {
            self.w.pop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn porter2_examples() {
        // примеры из описания алгоритма Snowball English
        let cases = [
            ("consign", "consign"),
            ("consigned", "consign"),
            ("consigning", "consign"),
            ("consignment", "consign"),
            ("consist", "consist"),
            ("consisted", "consist"),
            ("consistency", "consist"),
            ("consistent", "consist"),
            ("consistently", "consist"),
            ("consisting", "consist"),
            ("consists", "consist"),
            ("consolation", "consol"),
            ("consolations", "consol"),
            ("consolatory", "consolatori"),
            ("console", "consol"),
            ("consoled", "consol"),
            ("consoles", "consol"),
            ("consolidate", "consolid"),
            ("consolidated", "consolid"),
            ("consolidating", "consolid"),
            ("consoling", "consol"),
            ("consolingly", "consol"),
            ("consols", "consol"),
            ("consonant", "conson"),
            ("consort", "consort"),
            ("consorted", "consort"),
            ("consorting", "consort"),
            ("conspicuous", "conspicu"),
            ("conspicuously", "conspicu"),
            ("conspiracy", "conspiraci"),
            ("conspirator", "conspir"),
            ("conspirators", "conspir"),
            ("conspire", "conspir"),
            ("conspired", "conspir"),
            ("conspiring", "conspir"),
            ("constable", "constabl"),
            ("constables", "constabl"),
            ("constance", "constanc"),
            ("constancy", "constanc"),
            ("constant", "constant"),
            ("knack", "knack"),
            ("knackeries", "knackeri"),
            ("knacks", "knack"),
            ("knag", "knag"),
            ("knave", "knave"),
            ("knaves", "knave"),
            ("knavish", "knavish"),
            ("kneaded", "knead"),
            ("kneading", "knead"),
            ("knee", "knee"),
            ("kneel", "kneel"),
            ("kneeled", "kneel"),
            ("kneeling", "kneel"),
            ("kneels", "kneel"),
            ("knees", "knee"),
            ("knell", "knell"),
            ("knelt", "knelt"),
            ("knew", "knew"),
            ("knick", "knick"),
            ("knif", "knif"),
            ("knife", "knife"),
            ("knight", "knight"),
            ("knightly", "knight"),
            ("knights", "knight"),
            ("knit", "knit"),
            ("knits", "knit"),
            ("knitted", "knit"),
            ("knitting", "knit"),
            ("knives", "knive"),
            ("knob", "knob"),
            ("knobs", "knob"),
            ("knock", "knock"),
            ("knocked", "knock"),
            ("knocker", "knocker"),
            ("knockers", "knocker"),
            ("knocking", "knock"),
            ("knocks", "knock"),
            ("knopp", "knopp"),
            ("knot", "knot"),
            ("knots", "knot"),
            // свои: слова корпуса
            ("operators", "oper"),
            ("operator", "oper"),
            ("operating", "oper"),
            ("happens", "happen"),
            ("happened", "happen"),
            ("infected", "infect"),
            ("generously", "generous"),
            ("cries", "cri"),
            ("ties", "tie"),
            ("gaps", "gap"),
            ("gas", "gas"),
            ("hopping", "hop"),
            ("hoped", "hope"),
            ("cry", "cri"),
            ("say", "say"),
            ("skies", "sky"),
            ("succeeded", "succeed"),
        ];
        for (word, want) in cases {
            assert_eq!(stem(word), want, "{word}");
        }
    }

    #[test]
    fn splits_words_like_postgres() {
        assert_eq!(terms("Who is Kal'tsit?"), ["kal", "tsit"]);
        assert_eq!(terms("IW-9 Sui-Xiang"), ["iw-9", "iw", "9", "sui-xiang", "sui", "xiang"]);
        assert_eq!(terms("The operators, the operator"), ["oper", "oper"]);
        assert_eq!(terms("Амия — кто?"), ["амия", "кто"]);
        assert_eq!(terms("well - spaced"), ["well", "space"]);
    }
}

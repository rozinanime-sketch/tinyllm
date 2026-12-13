//! Обучение BPE: раз за разом сливаем самую частую пару соседних токенов.
//!
//! Пересчитывать все пары после каждого слияния слишком дорого, поэтому храним
//! счётчики пар и индекс «пара -> слова, где она встречается» и обновляем только
//! затронутые слова.

use std::collections::HashMap;

use crate::pretok::pretokenize;

type Pair = (u32, u32);

/// Заменяет все вхождения `pair` (слева направо, без перекрытий) на `new`.
pub(crate) fn merge_pair(ids: &[u32], pair: Pair, new: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            out.push(new);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Многобайтовая буква, встретившаяся меньше стольких раз, остаётся байтами: на редкие
/// символы (иероглиф в одной реплике) не тратим слияния.
const MIN_CHAR_COUNT: i64 = 20;

/// Какую долю бюджета словаря разрешено потратить на предпроход «соберём каждую букву целиком».
///
/// Каждый иероглиф стоит два слияния, поэтому на большом словаре CJK-предпроход съедал весь
/// бюджет: в словаре на 32k 22% токенов оказывались мёртвыми (их нет в тексте), а на слияния
/// слов ничего не оставалось. Ограничение в четверть бюджета оставляет словам основное.
/// Для чисто китайского корпуса делитель стоит увеличить (или убрать ограничение).
const CHAR_BUDGET_DIV: usize = 4;

/// Возвращает до `n_merges` слияний. Останавливается раньше, если пар,
/// встречающихся хотя бы дважды, больше нет.
///
/// Буква не делится между токенами. Побайтовый BPE иначе сливает «о» с первым байтом
/// следующей русской буквы: такой токен не текст, модель, выдав его, может продолжить не тем
/// (в ответе «�»), а русское слово выходит почти по байту на токен. Поэтому:
/// 1. сначала — слияния, собирающие каждую частую многобайтовую букву (у них самые ранние
///    номера, и `encode` собирает буквы раньше всего остального);
/// 2. дальше сливаются только пары, где оба токена — целые буквы (или пара сама собирает
///    целую букву из байтов).
pub(crate) fn learn_merges(texts: &[&str], n_merges: usize, verbose: bool) -> Vec<Pair> {
    // одинаковые слова обрабатываем один раз, с весом = частота
    let mut freq: HashMap<&str, i64> = HashMap::new();
    for t in texts {
        for w in pretokenize(t) {
            *freq.entry(w).or_default() += 1;
        }
    }
    let mut freq: Vec<(&str, i64)> = freq.into_iter().collect();
    freq.sort_unstable(); // порядок HashMap случаен, а результат должен быть воспроизводимым

    // байты токенов; целый ли токен (правильный UTF-8)
    let mut bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut merges: Vec<Pair> = Vec::with_capacity(n_merges);
    // 1. частые многобайтовые буквы — по убыванию частоты, пока хватает слияний
    let mut chars: HashMap<char, i64> = HashMap::new();
    for &(w, c) in &freq {
        for ch in w.chars().filter(|ch| ch.len_utf8() > 1) {
            *chars.entry(ch).or_default() += c;
        }
    }
    let mut chars: Vec<(char, i64)> = chars.into_iter().filter(|&(_, c)| c >= MIN_CHAR_COUNT).collect();
    chars.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // id токена для каждого префикса байтов буквы: общие префиксы (E2 96 у «■» и «▲») — один раз
    let mut prefix: HashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
    let char_budget = (n_merges / CHAR_BUDGET_DIV).max(1);
    for &(ch, _) in &chars {
        let mut buf = [0u8; 4];
        let enc = ch.encode_utf8(&mut buf).as_bytes();
        let need = (1..enc.len()).filter(|&k| !prefix.contains_key(&enc[..=k])).count();
        if merges.len() + need > char_budget {
            break;
        }
        for k in 1..enc.len() {
            if prefix.contains_key(&enc[..=k]) {
                continue;
            }
            let pair = (prefix[&enc[..k]], enc[k] as u32);
            let id = 256 + merges.len() as u32;
            merges.push(pair);
            bytes.push(enc[..=k].to_vec());
            prefix.insert(enc[..=k].to_vec(), id);
        }
    }
    let n_char_merges = merges.len();
    // слова — по буквам: собранная буква одним токеном, редкая — байтами
    let mut words: Vec<(Vec<u32>, i64)> = freq
        .iter()
        .map(|&(w, c)| {
            let mut ids = Vec::new();
            for ch in w.chars() {
                let mut buf = [0u8; 4];
                let enc = ch.encode_utf8(&mut buf).as_bytes();
                match prefix.get(enc) {
                    Some(&id) => ids.push(id),
                    None => ids.extend(enc.iter().map(|&b| b as u32)),
                }
            }
            (ids, c)
        })
        .collect();
    if verbose {
        eprintln!("bpe: {} unique words, {} merges assemble {} multi-byte letters", words.len(), n_char_merges, chars.len().min(n_char_merges));
    }

    // 2. обычный BPE, но только по допустимым парам
    let mut whole: Vec<bool> = bytes.iter().map(|b| std::str::from_utf8(b).is_ok()).collect();
    let allowed = |p: Pair, bytes: &[Vec<u8>], whole: &[bool]| {
        (whole[p.0 as usize] && whole[p.1 as usize]) || {
            let mut b = bytes[p.0 as usize].clone();
            b.extend_from_slice(&bytes[p.1 as usize]);
            std::str::from_utf8(&b).is_ok()
        }
    };
    let mut counts: HashMap<Pair, i64> = HashMap::new();
    let mut index: HashMap<Pair, Vec<usize>> = HashMap::new();
    for (wi, (ids, c)) in words.iter().enumerate() {
        for w in ids.windows(2) {
            let p = (w[0], w[1]);
            if allowed(p, &bytes, &whole) {
                *counts.entry(p).or_default() += c;
                index.entry(p).or_default().push(wi);
            }
        }
    }

    while merges.len() < n_merges {
        // самая частая пара; при равенстве — меньшая по номерам, для детерминизма
        let best = counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)));
        let Some((&pair, &count)) = best else { break };
        if count < 2 {
            break;
        }
        let new = 256 + merges.len() as u32;
        merges.push(pair);
        let mut b = bytes[pair.0 as usize].clone();
        b.extend_from_slice(&bytes[pair.1 as usize]);
        whole.push(std::str::from_utf8(&b).is_ok());
        bytes.push(b);

        // индекс может содержать повторы и устаревшие записи: проверяем каждое слово заново
        let mut affected = index.remove(&pair).unwrap_or_default();
        affected.sort_unstable();
        affected.dedup();
        for wi in affected {
            let (ids, c) = &mut words[wi];
            if !ids.windows(2).any(|w| (w[0], w[1]) == pair) {
                continue;
            }
            for w in ids.windows(2) {
                // недопустимые пары не считаются
                if let Some(e) = counts.get_mut(&(w[0], w[1])) {
                    *e -= *c;
                    if *e == 0 {
                        counts.remove(&(w[0], w[1]));
                    }
                }
            }
            *ids = merge_pair(ids, pair, new);
            for w in ids.windows(2) {
                let p = (w[0], w[1]);
                if !allowed(p, &bytes, &whole) {
                    continue;
                }
                *counts.entry(p).or_default() += *c;
                // новые пары — только те, что содержат свежий токен; остальные уже в индексе
                if p.0 == new || p.1 == new {
                    index.entry(p).or_default().push(wi);
                }
            }
        }

        if verbose && merges.len().is_multiple_of(500) {
            eprintln!("bpe: {} merges, last pair seen {count} times", merges.len());
        }
    }
    merges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_pair_is_left_to_right() {
        assert_eq!(merge_pair(&[1, 1, 1, 2, 1, 1], (1, 1), 9), vec![9, 1, 2, 9]);
    }

    #[test]
    fn most_frequent_pair_first() {
        // "ab" встречается 3 раза, "abc" (уже как [256, c]) — 2 раза
        let m = learn_merges(&["ab ab ab abc abc"], 10, false);
        let (a, b, c, sp) = (b'a' as u32, b'b' as u32, b'c' as u32, b' ' as u32);
        assert_eq!(m[0], (a, b));
        // дальше: " " + "ab" (4 раза: " ab" ×2, " abc" ×2)
        assert_eq!(m[1], (sp, 256));
        assert!(m.contains(&(257, c)) || m.contains(&(256, c)));
    }

    #[test]
    fn letters_are_never_split() {
        // «оп» часто, но слить «о» с первым байтом «п» нельзя: сначала буквы, потом пары букв
        let text = "оп оп оп оп ".repeat(10);
        let m = learn_merges(&[&text], 20, false);
        let tok = crate::Tokenizer::from_merges(m, &[]);
        for id in 256..tok.vocab_size() as u32 {
            assert!(std::str::from_utf8(tok.token_bytes(id)).is_ok(), "token {id} is not whole letters: {:?}", tok.token_bytes(id));
        }
        // «оп» — один токен (с пробелом впереди — тоже)
        assert_eq!(tok.encode(" оп").len(), 1);
        assert_eq!(tok.decode(&tok.encode(&text)), text);
    }
}

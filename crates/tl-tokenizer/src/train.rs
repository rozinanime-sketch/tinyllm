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

/// Возвращает до `n_merges` слияний. Останавливается раньше, если пар,
/// встречающихся хотя бы дважды, больше нет.
pub(crate) fn learn_merges(texts: &[&str], n_merges: usize, verbose: bool) -> Vec<Pair> {
    // одинаковые слова обрабатываем один раз, с весом = частота
    let mut freq: HashMap<&str, i64> = HashMap::new();
    for t in texts {
        for w in pretokenize(t) {
            *freq.entry(w).or_default() += 1;
        }
    }
    let mut words: Vec<(Vec<u32>, i64)> =
        freq.into_iter().map(|(w, c)| (w.bytes().map(u32::from).collect(), c)).collect();
    words.sort_unstable(); // порядок HashMap случаен, а результат должен быть воспроизводимым
    if verbose {
        eprintln!("bpe: {} unique words", words.len());
    }

    let mut counts: HashMap<Pair, i64> = HashMap::new();
    let mut index: HashMap<Pair, Vec<usize>> = HashMap::new();
    for (wi, (ids, c)) in words.iter().enumerate() {
        for w in ids.windows(2) {
            *counts.entry((w[0], w[1])).or_default() += c;
            index.entry((w[0], w[1])).or_default().push(wi);
        }
    }

    let mut merges = Vec::with_capacity(n_merges);
    for step in 0..n_merges {
        // самая частая пара; при равенстве — меньшая по номерам, для детерминизма
        let best = counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)));
        let Some((&pair, &count)) = best else { break };
        if count < 2 {
            break;
        }
        let new = 256 + step as u32;
        merges.push(pair);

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
                let p = (w[0], w[1]);
                let e = counts.get_mut(&p).expect("pair count must exist");
                *e -= *c;
                if *e == 0 {
                    counts.remove(&p);
                }
            }
            *ids = merge_pair(ids, pair, new);
            for w in ids.windows(2) {
                let p = (w[0], w[1]);
                *counts.entry(p).or_default() += *c;
                // новые пары — только те, что содержат свежий токен; остальные уже в индексе
                if p.0 == new || p.1 == new {
                    index.entry(p).or_default().push(wi);
                }
            }
        }

        if verbose && (step + 1) % 500 == 0 {
            eprintln!("bpe: {} merges, last pair seen {count} times", step + 1);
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
}

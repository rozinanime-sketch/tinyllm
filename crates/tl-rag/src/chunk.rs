//! Нарезка документа на фрагменты для поиска.
//!
//! Режем по строкам (репликам, абзацам), чтобы не рвать фразы. Каждый фрагмент
//! начинается с заголовка документа: и поиску, и LLM нужно знать, откуда текст.
//! Соседние фрагменты перекрываются на пару строк, чтобы мысль на стыке не терялась.

#[derive(Clone, Copy, Debug)]
pub struct ChunkConfig {
    /// После стольких слов фрагмент закрывается на ближайшей границе строки.
    pub target_words: usize,
    /// Строка длиннее этого режется по словам.
    pub max_words: usize,
    /// Сколько последних строк фрагмента повторить в начале следующего.
    pub overlap_lines: usize,
    /// Заголовок раздела (`[Profile]`) начинает новый фрагмент, если в текущем уже столько слов.
    pub min_words_before_section: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        ChunkConfig { target_words: 180, max_words: 260, overlap_lines: 2, min_words_before_section: 60 }
    }
}

fn words(s: &str) -> usize {
    s.split_whitespace().count()
}

fn is_section_header(line: &str) -> bool {
    line.starts_with('[') && line.ends_with(']') && words(line) <= 6
}

/// Делит слишком длинную строку на куски не длиннее `max` слов.
fn split_long(line: &str, max: usize) -> Vec<String> {
    let ws: Vec<&str> = line.split_whitespace().collect();
    if ws.len() <= max {
        return vec![line.to_string()];
    }
    ws.chunks(max).map(|c| c.join(" ")).collect()
}

/// Возвращает тексты фрагментов. Первая строка документа (заголовок) повторяется в каждом.
pub fn chunk_document(title: &str, body: &str, cfg: &ChunkConfig) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for l in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
        lines.extend(split_long(l, cfg.max_words));
    }
    // тело документа обычно начинается с заголовка (так его сохраняет tl-data), иногда
    // расширенного: «Operator file: Amiya (Caster, rhodes)». Берём эту строку как заголовок
    // фрагментов, чтобы не дублировать и не терять подробности.
    let heading = match lines.first() {
        Some(first) if first.starts_with(title) => lines.remove(0),
        _ => title.to_string(),
    };
    let title = heading.as_str();

    let mut chunks = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut cur_words = 0;
    // сколько строк в начале `cur` — перекрытие с предыдущим фрагментом
    let mut carried = 0;
    let flush = |cur: &mut Vec<String>, chunks: &mut Vec<String>| {
        chunks.push(format!("{title}\n{}", cur.join("\n")));
    };

    for line in lines {
        let w = words(&line);
        let section_break = is_section_header(&line) && cur_words >= cfg.min_words_before_section;
        if (cur_words + w > cfg.target_words && cur.len() > carried) || section_break {
            flush(&mut cur, &mut chunks);
            let keep = if section_break { 0 } else { cfg.overlap_lines.min(cur.len()) };
            cur = cur.split_off(cur.len() - keep);
            cur_words = cur.iter().map(|l| words(l)).sum();
            carried = cur.len();
        }
        cur_words += w;
        cur.push(line);
    }
    if cur.len() > carried {
        flush(&mut cur, &mut chunks);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ChunkConfig {
        ChunkConfig { target_words: 10, max_words: 8, overlap_lines: 1, min_words_before_section: 3 }
    }

    #[test]
    fn short_document_is_one_chunk() {
        let c = chunk_document("T", "T\n\nAmiya: Hello.\nDoctor: Hi.", &ChunkConfig::default());
        assert_eq!(c, vec!["T\nAmiya: Hello.\nDoctor: Hi."]);
        // расширенный заголовок в теле заменяет короткий
        let c = chunk_document("Op: A", "Op: A (Caster)\nText.", &ChunkConfig::default());
        assert_eq!(c, vec!["Op: A (Caster)\nText."]);
    }

    #[test]
    fn long_document_splits_with_overlap() {
        let body = "a b c d\ne f g h\ni j k l\nm n o p\nq r s t";
        let c = chunk_document("T", body, &cfg());
        assert_eq!(c[0], "T\na b c d\ne f g h");
        // следующий фрагмент начинается с последней строки предыдущего
        assert!(c[1].starts_with("T\ne f g h\ni j k l"));
        // все строки куда-то попали
        let all = c.join("\n");
        for l in body.lines() {
            assert!(all.contains(l), "lost line {l}");
        }
    }

    #[test]
    fn sections_start_new_chunks_and_long_lines_split() {
        let body = "[Profile]\none two three four\n[Archive File 1]\nfive six\n";
        let c = chunk_document("Op", body, &cfg());
        assert_eq!(c, vec!["Op\n[Profile]\none two three four", "Op\n[Archive File 1]\nfive six"]);

        let long = (0..20).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
        let c = chunk_document("L", &long, &cfg());
        // заголовок + не больше двух кусков по 8 слов (кусок перекрытия и новый)
        assert!(c.iter().all(|x| words(x) <= 1 + 8 + 8), "{c:?}");
        assert!(c.last().unwrap().ends_with("19"));
    }
}

//! Индекс фрагментов в PostgreSQL и поиск по нему с ранжированием BM25.
//!
//! Встроенный `ts_rank` не учитывает редкость слова: в корпусе, где «Doctor» есть
//! почти везде, он заглушает редкие и важные слова вроде «Babel». BM25 даёт
//! слову вес idf = ln(1 + (N - df + 0.5) / (df + 0.5)), где df — в скольких
//! фрагментах слово встречается, и насыщает вклад частых повторов.

use postgres::{Client, NoTls};

use crate::chunk::{chunk_document, ChunkConfig};
use crate::Result;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS chunks (
    id      BIGSERIAL PRIMARY KEY,
    doc_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx     INT NOT NULL,
    text    TEXT NOT NULL,
    n_words INT NOT NULL,
    tsv     TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (doc_id, idx)
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);

-- статистика для BM25: idf каждого слова и средняя длина фрагмента по коллекции
CREATE TABLE IF NOT EXISTS rag_idf (
    collection TEXT NOT NULL,
    lexeme     TEXT NOT NULL,
    idf        REAL NOT NULL,
    PRIMARY KEY (collection, lexeme)
);
CREATE TABLE IF NOT EXISTS rag_stats (
    collection TEXT PRIMARY KEY,
    n_chunks   INT NOT NULL,
    avg_words  REAL NOT NULL
);
-- обратный индекс: для каждого слова — фрагменты, где оно есть, и сколько раз.
-- Поиск трогает только списки слов запроса, а не весь текст каждого кандидата
CREATE TABLE IF NOT EXISTS rag_postings (
    collection TEXT NOT NULL,
    lexeme     TEXT NOT NULL,
    chunk_id   BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    tf         INT NOT NULL,
    PRIMARY KEY (collection, lexeme, chunk_id)
);
-- дословный поиск цитат (ILIKE '%…%') по триграммам: BM25 не находит реплики
-- из служебных слов вроде «I said OUT OF THE WAY!»
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE INDEX IF NOT EXISTS chunks_text_trgm ON chunks USING GIN (text gin_trgm_ops);
";

/// BM25 по фрагментам коллекции. Кандидаты — фрагменты, где есть хотя бы одно слово
/// запроса (запрос из websearch_to_tsquery с заменой «И» на «ИЛИ»), фразы вроде
/// «kal'tsit» остаются фразами. Частоты слов берутся из обратного индекса `rag_postings`.
const SEARCH: &str = "
WITH q AS (
    SELECT replace(websearch_to_tsquery('english', $2)::text, ' & ', ' | ')::tsquery AS query
),
terms AS (
    SELECT DISTINCT t.lexeme, i.idf
    FROM unnest(to_tsvector('english', $2)) t
    JOIN rag_idf i ON i.collection = $1 AND i.lexeme = t.lexeme
),
stats AS (SELECT avg_words FROM rag_stats WHERE collection = $1),
scored AS (
    SELECT p.chunk_id,
           sum(terms.idf * (p.tf * 2.2) / (p.tf + 1.2 * (0.25 + 0.75 * c.n_words / stats.avg_words)))::REAL AS score
    FROM terms
    JOIN rag_postings p ON p.collection = $1 AND p.lexeme = terms.lexeme
    JOIN chunks c ON c.id = p.chunk_id
    CROSS JOIN stats
    GROUP BY p.chunk_id
)
SELECT c.id, d.title, d.canon, c.text, scored.score
FROM scored
JOIN chunks c ON c.id = scored.chunk_id
JOIN documents d ON d.id = c.doc_id
CROSS JOIN q
WHERE d.collection = $1 AND c.tsv @@ q.query
ORDER BY score DESC, c.id
LIMIT $3
";

/// Заполняет обратный индекс коллекции по уже построенным фрагментам.
const FILL_POSTINGS: &str = "
INSERT INTO rag_postings (collection, lexeme, chunk_id, tf)
SELECT $1, u.lexeme, c.id, coalesce(array_length(u.positions, 1), 1)
FROM chunks c
JOIN documents d ON d.id = c.doc_id
CROSS JOIN LATERAL unnest(c.tsv) u
WHERE d.collection = $1
";

#[derive(Clone, Debug)]
pub struct Hit {
    pub chunk_id: i64,
    pub title: String,
    pub canon: bool,
    pub text: String,
    pub score: f32,
}

pub struct Index {
    client: Client,
    /// Имена операторов коллекции (из названий досье) — для поиска по сущности.
    operators: std::collections::HashMap<String, Vec<String>>,
    /// Названия сцен коллекции (в порядке документов) — для поиска сцены по названию.
    scenes: std::collections::HashMap<String, Vec<String>>,
    /// Коллекции, у которых обратный индекс точно заполнен.
    postings: std::collections::HashSet<String>,
    /// Переранжирование кандидатов BM25 (см. [`crate::rerank`]); без него — чистый BM25.
    reranker: Option<crate::rerank::Reranker>,
}

/// Сколько кандидатов BM25 отдавать на переранжирование.
pub const RERANK_CANDIDATES: i64 = 12;

impl Index {
    pub fn connect(url: &str) -> Result<Index> {
        let mut client = Client::connect(url, NoTls)?;
        client.batch_execute(SCHEMA)?;
        Ok(Index { client, operators: Default::default(), scenes: Default::default(), postings: Default::default(), reranker: None })
    }

    /// Перестраивает фрагменты коллекции из таблицы documents и пересчитывает статистику BM25.
    /// Возвращает (документов, фрагментов).
    pub fn rebuild(&mut self, collection: &str, cfg: &ChunkConfig) -> Result<(usize, usize)> {
        let docs = self.client.query(
            "SELECT id, title, body FROM documents WHERE collection = $1 ORDER BY id",
            &[&collection],
        )?;
        let mut tx = self.client.transaction()?;
        tx.execute(
            "DELETE FROM chunks WHERE doc_id IN (SELECT id FROM documents WHERE collection = $1)",
            &[&collection],
        )?;
        let insert = tx.prepare("INSERT INTO chunks (doc_id, idx, text, n_words) VALUES ($1, $2, $3, $4)")?;
        let mut n_chunks = 0;
        for row in &docs {
            let (id, title, body): (i64, &str, &str) = (row.get(0), row.get(1), row.get(2));
            for (i, text) in chunk_document(title, body, cfg).iter().enumerate() {
                let n_words = text.split_whitespace().count() as i32;
                tx.execute(&insert, &[&id, &(i as i32), text, &n_words])?;
                n_chunks += 1;
            }
        }

        tx.execute("DELETE FROM rag_postings WHERE collection = $1", &[&collection])?;
        tx.execute(FILL_POSTINGS, &[&collection])?;
        tx.execute("DELETE FROM rag_idf WHERE collection = $1", &[&collection])?;
        tx.execute(
            "INSERT INTO rag_idf (collection, lexeme, idf)
             SELECT $1, word, ln(1 + ($2::REAL - ndoc + 0.5) / (ndoc + 0.5))
             FROM ts_stat(format(
                 'SELECT c.tsv FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.collection = %L', $1::TEXT))",
            &[&collection, &(n_chunks as f32)],
        )?;
        tx.execute(
            "INSERT INTO rag_stats (collection, n_chunks, avg_words)
             SELECT $1, count(*), coalesce(avg(c.n_words), 1)
             FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.collection = $1
             ON CONFLICT (collection) DO UPDATE SET n_chunks = EXCLUDED.n_chunks, avg_words = EXCLUDED.avg_words",
            &[&collection],
        )?;
        tx.commit()?;
        self.postings.insert(collection.to_string());
        Ok((docs.len(), n_chunks))
    }

    /// Индексы, построенные до появления `rag_postings`, дополняются при первом поиске.
    fn ensure_postings(&mut self, collection: &str) -> Result<()> {
        if self.postings.contains(collection) {
            return Ok(());
        }
        let filled: bool = self
            .client
            .query_one("SELECT EXISTS (SELECT 1 FROM rag_postings WHERE collection = $1)", &[&collection])?
            .get(0);
        if !filled {
            self.client.execute(FILL_POSTINGS, &[&collection])?;
        }
        self.postings.insert(collection.to_string());
        Ok(())
    }

    /// Проверенные русские названия коллекции (`tl-data aliases`). Если таблицы ещё нет — пусто.
    pub fn names(&mut self, collection: &str) -> Result<crate::names::Names> {
        let rows = match self.client.query(
            "SELECT alias, canonical FROM aliases WHERE collection = $1 AND verified",
            &[&collection],
        ) {
            Ok(rows) => rows,
            Err(e) if e.code() == Some(&postgres::error::SqlState::UNDEFINED_TABLE) => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        Ok(crate::names::Names::new(rows.iter().map(|r| (r.get(0), r.get(1)))))
    }

    /// Канонические документы коллекции (для генерации обучающих пар).
    pub fn documents(&mut self, collection: &str) -> Result<Vec<crate::qa::Doc>> {
        let rows = self.client.query(
            "SELECT title, coalesce(metadata->>'kind', ''), body FROM documents
             WHERE collection = $1 AND canon ORDER BY external_id",
            &[&collection],
        )?;
        Ok(rows.iter().map(|r| crate::qa::Doc { title: r.get(0), kind: r.get(1), body: r.get(2) }).collect())
    }

    /// Поиск с учётом сущностей: если в запросе есть имя оператора, сначала идут лучшие
    /// фрагменты его досье, затем обычная выдача BM25. Без этого имя тонет в десятках сцен,
    /// где персонаж просто говорит, и досье не попадает даже в первую шестёрку.
    pub fn set_reranker(&mut self, reranker: Option<crate::rerank::Reranker>) {
        self.reranker = reranker;
    }

    pub fn has_reranker(&self) -> bool {
        self.reranker.is_some()
    }

    /// Поиск: BM25, а с переранжированием — лучшие `limit` из [`RERANK_CANDIDATES`] кандидатов.
    pub fn search(&mut self, collection: &str, query: &str, limit: i64) -> Result<Vec<Hit>> {
        if self.reranker.is_none() {
            return self.search_bm25(collection, query, limit);
        }
        let candidates = self.search_bm25(collection, query, limit.max(RERANK_CANDIDATES))?;
        let names = self.operator_names(collection)?.to_vec();
        let reranker = self.reranker.as_ref().unwrap();
        let mut hits = reranker.rerank(query, &names, candidates);
        hits.truncate(limit.max(0) as usize);
        Ok(hits)
    }

    /// Чистый BM25: сначала фрагменты досье названных в запросе операторов, потом остальное.
    pub fn search_bm25(&mut self, collection: &str, query: &str, limit: i64) -> Result<Vec<Hit>> {
        self.ensure_postings(collection)?;
        let names = find_names(query, self.operator_names(collection)?);
        let mut hits: Vec<Hit> = Vec::new();
        // названная в вопросе сцена — её первый кусок: там краткое содержание, а BM25
        // по словам названия поднимает любые куски сцены, часто без него
        let scenes = match_scenes(query, self.scene_titles(collection)?);
        if !scenes.is_empty() {
            let rows = self.client.query(
                "SELECT c.id, d.title, d.canon, c.text, 0::REAL FROM chunks c JOIN documents d ON d.id = c.doc_id
                 WHERE d.collection = $1 AND d.title = ANY($2) AND c.idx = 0 ORDER BY d.external_id LIMIT $3",
                &[&collection, &scenes, &limit],
            )?;
            hits = rows_to_hits(&rows);
        }
        if !names.is_empty() {
            let titles: Vec<String> = names.iter().map(|n| format!("{OPERATOR_FILE}{n}")).collect();
            let per_name = (ENTITY_CHUNKS * names.len()) as i64;
            let sql = SEARCH.replace("WHERE d.collection = $1", "WHERE d.collection = $1 AND d.title = ANY($4)");
            for h in rows_to_hits(&self.client.query(&sql, &[&collection, &query, &per_name.min(limit), &titles])?) {
                if (hits.len() as i64) < limit && !hits.iter().any(|x| x.chunk_id == h.chunk_id) {
                    hits.push(h);
                }
            }
        }
        let bm25 = rows_to_hits(&self.client.query(SEARCH, &[&collection, &query, &limit])?);
        // у найденных по названию — оценка лучшего из BM25, как у цитат
        let best = bm25.first().map_or(0.0, |h| h.score);
        hits.iter_mut().filter(|h| h.score == 0.0).for_each(|h| h.score = best);
        // цитата в вопросе — куски, где она есть дословно (с оценкой лучшего из BM25)
        if let Some(quote) = crate::rerank::quoted(query).filter(|q| q.split_whitespace().count() >= 3) {
            let pattern = format!("%{}%", quote.trim().replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"));
            let rows = self.client.query(
                "SELECT c.id, d.title, d.canon, c.text, $3::REAL FROM chunks c JOIN documents d ON d.id = c.doc_id
                 WHERE d.collection = $1 AND c.text ILIKE $2 ORDER BY c.id LIMIT $4",
                &[&collection, &pattern, &best, &QUOTE_CHUNKS],
            )?;
            for h in rows_to_hits(&rows) {
                if (hits.len() as i64) < limit && !hits.iter().any(|x| x.chunk_id == h.chunk_id) {
                    hits.push(h);
                }
            }
        }
        for h in bm25 {
            if hits.len() as i64 >= limit {
                break;
            }
            if !hits.iter().any(|x| x.chunk_id == h.chunk_id) {
                hits.push(h);
            }
        }
        Ok(hits)
    }

    /// Полные названия сцен «Событие — Сцена» в порядке документов (запоминаются на сеанс).
    pub fn scene_titles(&mut self, collection: &str) -> Result<&[String]> {
        if !self.scenes.contains_key(collection) {
            let rows = self.client.query(
                "SELECT title FROM documents WHERE collection = $1 AND metadata->>'kind' = 'story' ORDER BY external_id",
                &[&collection],
            )?;
            self.scenes.insert(collection.to_string(), rows.iter().map(|r| r.get(0)).collect());
        }
        Ok(&self.scenes[collection])
    }

    /// Имена из названий досье «Operator file: X», длинные первыми (запоминаются на сеанс).
    pub fn operator_names(&mut self, collection: &str) -> Result<&[String]> {
        if !self.operators.contains_key(collection) {
            let rows = self.client.query(
                "SELECT DISTINCT substr(title, length($2) + 1) FROM documents
                 WHERE collection = $1 AND starts_with(title, $2)",
                &[&collection, &OPERATOR_FILE],
            )?;
            let mut names: Vec<String> = rows.iter().map(|r| r.get(0)).collect();
            names.sort_by_key(|n: &String| std::cmp::Reverse(n.len()));
            self.operators.insert(collection.to_string(), names);
        }
        Ok(&self.operators[collection])
    }
}

/// Много поисков сразу: `threads` потоков, у каждого своё соединение с базой (у Postgres
/// на соединение — отдельный процесс, так что запросы правда идут параллельно).
/// Повторяющиеся запросы выполняются один раз. Прогресс печатается в stderr.
/// С `rerank` (путь к ранжировщику) каждый поток переранжирует найденное.
pub fn search_many(
    url: &str,
    collection: &str,
    queries: &[String],
    limit: i64,
    threads: usize,
    rerank: Option<&str>,
) -> Result<std::collections::HashMap<String, Vec<Hit>>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut unique: Vec<&String> = queries.iter().collect();
    unique.sort();
    unique.dedup();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    type Found = Vec<(String, Vec<Hit>)>;
    let parts: Vec<Result<Found>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| -> Result<Found> {
                    let mut index = Index::connect(url)?;
                    if let Some(path) = rerank {
                        index.set_reranker(Some(crate::rerank::Reranker::load(path)?));
                    }
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(q) = unique.get(i) else { return Ok(out) };
                        out.push(((*q).clone(), index.search(collection, q, limit)?));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_multiple_of(500) || n == unique.len() {
                            eprintln!("search: {n}/{} ({:.0}s)", unique.len(), t0.elapsed().as_secs_f64());
                        }
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().expect("search thread panicked")).collect()
    });
    let mut all = std::collections::HashMap::new();
    for part in parts {
        all.extend(part?);
    }
    Ok(all)
}

const OPERATOR_FILE: &str = "Operator file: ";
/// Сколько сцен брать по одному названию («0-1» — это и Before, и After Operation).
const SCENE_DOCS: usize = 2;

/// Сцены (полные названия из `titles`), названные в вопросе. Полное короткое название
/// («IW-9 Sui-Xiang (Before Operation)») находится в любом вопросе; без части в скобках
/// («1-7 The Tyrant») или один код («0-1») — только в вопросе о сцене, иначе «Azure»
/// или «Belonging» находились бы в вопросах совсем не про сцены.
pub fn match_scenes(query: &str, titles: &[String]) -> Vec<String> {
    let short = |t: &str| t.split_once(" — ").map_or(t, |(_, r)| r).to_string();
    let base = |t: &str| {
        let s = short(t);
        s.rsplit_once(" (").map_or(s.clone(), |(b, _)| b.to_string())
    };
    let code = |t: &str| {
        let s = short(t);
        let c = s.split(' ').next().unwrap_or("").to_string();
        (c.contains('-') && c.chars().any(|ch| ch.is_ascii_digit())).then_some(c)
    };
    let scene_question = crate::rerank::asks_about_scene(query);
    let keys: [&dyn Fn(&str) -> Option<String>; 3] =
        [&|t| Some(short(t)), &|t| scene_question.then(|| base(t)), &|t| if scene_question { code(t) } else { None }];
    for key in keys {
        let mut names: Vec<String> = titles.iter().filter_map(|t| key(t)).filter(|k| k.len() > 2).collect();
        names.sort_by_key(|n| std::cmp::Reverse(n.len()));
        names.dedup();
        let found = find_names(query, &names);
        if !found.is_empty() {
            return titles.iter().filter(|t| key(t).is_some_and(|k| found.contains(&k))).take(SCENE_DOCS).cloned().collect();
        }
    }
    Vec::new()
}
/// Сколько фрагментов досье брать на каждое имя из запроса.
const ENTITY_CHUNKS: usize = 2;
/// Сколько кусков с дословной цитатой брать (одна реплика бывает в нескольких сценах).
const QUOTE_CHUNKS: i64 = 3;

fn rows_to_hits(rows: &[postgres::Row]) -> Vec<Hit> {
    rows.iter()
        .map(|r| Hit { chunk_id: r.get(0), title: r.get(1), canon: r.get(2), text: r.get(3), score: r.get(4) })
        .collect()
}

/// Имена из `names` (длинные первыми), встречающиеся в тексте целым словом и с учётом регистра:
/// «W» находится в «Где родилась W?», но не в «What» и не в «Warfarin»; «Ch'en's» даёт «Ch'en».
/// Найденный участок текста закрывается, так что «Ch'en the Holungday» не даст ещё и «Ch'en».
pub fn find_names(text: &str, names: &[String]) -> Vec<String> {
    let mut taken = vec![false; text.len()];
    let mut out = Vec::new();
    for name in names {
        for (i, _) in text.match_indices(name.as_str()) {
            let end = i + name.len();
            let before_ok = !text[..i].chars().next_back().is_some_and(char::is_alphanumeric);
            let after_ok = !text[end..].chars().next().is_some_and(char::is_alphanumeric);
            if before_ok && after_ok && !taken[i..end].iter().any(|&t| t) {
                taken[i..end].iter_mut().for_each(|t| *t = true);
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_whole_names_longest_first() {
        let names: Vec<String> =
            ["Ch'en the Holungday", "Ch'en", "Amiya", "W", "Warfarin"].iter().map(|s| s.to_string()).collect();
        assert_eq!(find_names("What race is Ch'en?", &names), ["Ch'en"]);
        assert_eq!(find_names("When is Ch'en's birthday?", &names), ["Ch'en"]);
        assert_eq!(find_names("Где родилась W?", &names), ["W"]);
        assert_eq!(find_names("What is Warfarin's class?", &names), ["Warfarin"]);
        assert_eq!(find_names("Who is Ch'en the Holungday?", &names), ["Ch'en the Holungday"]);
        assert_eq!(find_names("Amiya and W", &names), ["Amiya", "W"]);
        assert!(find_names("Who is Amiyas?", &names).is_empty());
    }

    #[test]
    fn finds_scenes_by_title_base_or_code() {
        let titles: Vec<String> = [
            "Evil Time Part 1 — 0-1 Collapse (Before Operation)",
            "Evil Time Part 1 — 0-1 Collapse (After Operation)",
            "Evil Time Part 1 — 0-10 Ruin (Before Operation)",
            "Azure — Azure (Interlude)",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(match_scenes("Кратко перескажи 0-1 Collapse (After Operation).", &titles), [titles[1].clone()]);
        assert_eq!(match_scenes("What happens in 0-1 Collapse?", &titles), titles[..2]);
        assert_eq!(match_scenes("Что происходит в 0-1?", &titles), titles[..2]);
        assert_eq!(match_scenes("Что происходит в 0-10?", &titles), [titles[2].clone()]);
        assert_eq!(match_scenes("What happens in Azure (Interlude)?", &titles), [titles[3].clone()]);
        // не вопрос о сцене: только полное название
        assert!(match_scenes("Who is Azure?", &titles).is_empty());
        assert!(match_scenes("Where was 0-1 recorded?", &titles).is_empty());
    }
}

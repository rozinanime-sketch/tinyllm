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
";

/// BM25 по фрагментам коллекции. Кандидаты — фрагменты, где есть хотя бы одно слово
/// запроса (запрос из websearch_to_tsquery с заменой «И» на «ИЛИ»), фразы вроде
/// «kal'tsit» остаются фразами.
const SEARCH: &str = "
WITH q AS (
    SELECT replace(websearch_to_tsquery('english', $2)::text, ' & ', ' | ')::tsquery AS query
),
terms AS (
    SELECT DISTINCT t.lexeme, i.idf
    FROM unnest(to_tsvector('english', $2)) t
    JOIN rag_idf i ON i.collection = $1 AND i.lexeme = t.lexeme
),
stats AS (SELECT avg_words FROM rag_stats WHERE collection = $1)
SELECT c.id, d.title, d.canon, c.text,
       sum(terms.idf * (u.tf * 2.2) / (u.tf + 1.2 * (0.25 + 0.75 * c.n_words / stats.avg_words)))::REAL AS score
FROM q, stats, chunks c
JOIN documents d ON d.id = c.doc_id
CROSS JOIN LATERAL (SELECT lexeme, array_length(positions, 1) AS tf FROM unnest(c.tsv)) u
JOIN terms ON terms.lexeme = u.lexeme
WHERE d.collection = $1 AND c.tsv @@ q.query
GROUP BY c.id, d.title, d.canon, c.text
ORDER BY score DESC
LIMIT $3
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
}

impl Index {
    pub fn connect(url: &str) -> Result<Index> {
        let mut client = Client::connect(url, NoTls)?;
        client.batch_execute(SCHEMA)?;
        Ok(Index { client, operators: Default::default() })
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
        Ok((docs.len(), n_chunks))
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
    pub fn search(&mut self, collection: &str, query: &str, limit: i64) -> Result<Vec<Hit>> {
        let names = find_names(query, self.operator_names(collection)?);
        let mut hits: Vec<Hit> = Vec::new();
        if !names.is_empty() {
            let titles: Vec<String> = names.iter().map(|n| format!("{OPERATOR_FILE}{n}")).collect();
            let per_name = (ENTITY_CHUNKS * names.len()) as i64;
            let sql = SEARCH.replace("WHERE d.collection = $1", "WHERE d.collection = $1 AND d.title = ANY($4)");
            hits = rows_to_hits(&self.client.query(&sql, &[&collection, &query, &per_name.min(limit), &titles])?);
        }
        for h in rows_to_hits(&self.client.query(SEARCH, &[&collection, &query, &limit])?) {
            if hits.len() as i64 >= limit {
                break;
            }
            if !hits.iter().any(|x| x.chunk_id == h.chunk_id) {
                hits.push(h);
            }
        }
        Ok(hits)
    }

    /// Имена из названий досье «Operator file: X», длинные первыми (запоминаются на сеанс).
    fn operator_names(&mut self, collection: &str) -> Result<&[String]> {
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

const OPERATOR_FILE: &str = "Operator file: ";
/// Сколько фрагментов досье брать на каждое имя из запроса.
const ENTITY_CHUNKS: usize = 2;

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
}

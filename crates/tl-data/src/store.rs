//! Хранилище документов в PostgreSQL.

use std::io::Write;

use postgres::{Client, NoTls};

use crate::{Document, Result};

const SCHEMA: &str = "
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    collection  TEXT NOT NULL,
    source      TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title       TEXT NOT NULL,
    url         TEXT,
    canon       BOOLEAN NOT NULL,
    lang        TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}',
    body        TEXT NOT NULL,
    tsv         TSVECTOR GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', title), 'A') ||
                    setweight(to_tsvector('english', body), 'B')
                ) STORED,
    fetched_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (collection, external_id)
);

CREATE INDEX IF NOT EXISTS documents_tsv_idx ON documents USING GIN (tsv);
CREATE INDEX IF NOT EXISTS documents_collection_idx ON documents (collection, source);

-- другие названия сущностей: «Амия» -> «Amiya». verified — сверено с нашими данными
CREATE TABLE IF NOT EXISTS aliases (
    collection TEXT NOT NULL,
    alias      TEXT NOT NULL,
    canonical  TEXT NOT NULL,
    kind       TEXT NOT NULL,
    source     TEXT NOT NULL,
    verified   BOOLEAN NOT NULL,
    PRIMARY KEY (collection, alias, canonical)
);
";

pub struct Store {
    client: Client,
}

/// Сводка по коллекции и источнику.
#[derive(Debug)]
pub struct Stats {
    pub collection: String,
    pub source: String,
    pub documents: i64,
    pub chars: i64,
}

impl Store {
    /// `url` вида `postgresql://user:password@host:port/db`.
    pub fn connect(url: &str) -> Result<Store> {
        Ok(Store { client: Client::connect(url, NoTls)? })
    }

    /// Создаёт таблицы и индексы, если их ещё нет.
    pub fn migrate(&mut self) -> Result<()> {
        self.client.batch_execute(SCHEMA)?;
        Ok(())
    }

    /// Вставляет документы или обновляет уже существующие, всё в одной транзакции.
    pub fn upsert(&mut self, docs: &[Document]) -> Result<usize> {
        let mut tx = self.client.transaction()?;
        let stmt = tx.prepare(
            "INSERT INTO documents
                 (collection, source, external_id, title, url, canon, lang, metadata, body)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
             ON CONFLICT (collection, external_id) DO UPDATE SET
                 source = EXCLUDED.source, title = EXCLUDED.title, url = EXCLUDED.url,
                 canon = EXCLUDED.canon, lang = EXCLUDED.lang, metadata = EXCLUDED.metadata,
                 body = EXCLUDED.body, fetched_at = now()",
        )?;
        for d in docs {
            tx.execute(
                &stmt,
                &[
                    &d.collection,
                    &d.source,
                    &d.external_id,
                    &d.title,
                    &d.url,
                    &d.canon,
                    &d.lang,
                    &d.metadata,
                    &d.body,
                ],
            )?;
        }
        tx.commit()?;
        Ok(docs.len())
    }

    /// Проверяет название из вики по нашим данным. У оператора должен совпасть внутренний id
    /// игры и английское имя; у остальных английское название должно встречаться в текстах.
    pub fn verify_name(&mut self, collection: &str, n: &crate::wiki::WikiName) -> Result<bool> {
        let row = match &n.game_id {
            Some(id) => self.client.query_opt(
                "SELECT 1 FROM documents WHERE collection = $1 AND metadata->>'char_id' = $2
                 AND lower(metadata->>'name') = lower($3) LIMIT 1",
                &[&collection, id, &n.en],
            )?,
            None => self.client.query_opt(
                "SELECT 1 FROM documents WHERE collection = $1 AND tsv @@ phraseto_tsquery('english', $2) LIMIT 1",
                &[&collection, &n.en],
            )?,
        };
        Ok(row.is_some())
    }

    /// Заменяет все названия из источника `source` новыми. Возвращает число сохранённых пар.
    pub fn replace_aliases(&mut self, collection: &str, source: &str, names: &[(crate::wiki::WikiName, bool)]) -> Result<usize> {
        let mut tx = self.client.transaction()?;
        tx.execute("DELETE FROM aliases WHERE collection = $1 AND source = $2", &[&collection, &source])?;
        let stmt = tx.prepare(
            "INSERT INTO aliases (collection, alias, canonical, kind, source, verified)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (collection, alias, canonical) DO UPDATE SET verified = aliases.verified OR EXCLUDED.verified",
        )?;
        let mut n = 0;
        for (name, verified) in names {
            if name.ru == name.en {
                continue; // «Mon3tr» -> «Mon3tr»: заменять нечего
            }
            tx.execute(&stmt, &[&collection, &name.ru, &name.en, &name.kind, &source, verified])?;
            n += 1;
        }
        tx.commit()?;
        Ok(n)
    }

    /// Названия, где русское или английское содержит `filter` (без учёта регистра).
    pub fn aliases(&mut self, collection: &str, filter: &str, limit: i64) -> Result<Vec<(String, String, String, bool)>> {
        let rows = self.client.query(
            "SELECT alias, canonical, kind, verified FROM aliases
             WHERE collection = $1 AND (alias ILIKE '%' || $2 || '%' OR canonical ILIKE '%' || $2 || '%')
             ORDER BY verified DESC, kind, alias LIMIT $3",
            &[&collection, &filter, &limit],
        )?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1), r.get(2), r.get(3))).collect())
    }

    pub fn stats(&mut self) -> Result<Vec<Stats>> {
        let rows = self.client.query(
            "SELECT collection, source, count(*), coalesce(sum(length(body)), 0)::BIGINT
             FROM documents GROUP BY 1, 2 ORDER BY 1, 2",
            &[],
        )?;
        Ok(rows
            .iter()
            .map(|r| Stats { collection: r.get(0), source: r.get(1), documents: r.get(2), chars: r.get(3) })
            .collect())
    }

    /// Полнотекстовый поиск: (заголовок, фрагмент с подсветкой) лучших совпадений.
    pub fn search(&mut self, collection: &str, query: &str, limit: i64) -> Result<Vec<(String, String)>> {
        let rows = self.client.query(
            "SELECT title,
                    ts_headline('english', body, q, 'MaxFragments=2, MaxWords=30, MinWords=10')
             FROM documents, websearch_to_tsquery('english', $2) q
             WHERE collection = $1 AND tsv @@ q
             ORDER BY ts_rank(tsv, q) DESC
             LIMIT $3",
            &[&collection, &query, &limit],
        )?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    /// Выгружает тексты коллекции одним файлом: корпус для обучения токенизатора и модели.
    /// После каждого документа стоит спецтокен `<|endoftext|>`. Возвращает число документов.
    pub fn export_corpus(&mut self, collection: &str, out: &mut impl Write) -> Result<usize> {
        let rows = self.client.query(
            "SELECT body FROM documents WHERE collection = $1 AND canon ORDER BY source, external_id",
            &[&collection],
        )?;
        for r in &rows {
            let body: &str = r.get(0);
            out.write_all(body.as_bytes())?;
            out.write_all(b"<|endoftext|>")?;
        }
        Ok(rows.len())
    }
}

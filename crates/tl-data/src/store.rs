//! Хранилище документов в файлах: `documents.jsonl` и `aliases.jsonl` в одном каталоге.
//!
//! Корпус маленький (десятки мегабайт), поэтому всё читается в память целиком, а запись
//! переписывает файл: сначала во временный, потом переименование — оборванная запись
//! не портит старые данные. Порядок документов — порядок первой вставки.

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::{Document, Result};

/// Другое название сущности: «Амия» -> «Amiya». `verified` — сверено с нашими данными.
#[derive(Clone, Debug, PartialEq)]
pub struct Alias {
    pub collection: String,
    pub alias: String,
    pub canonical: String,
    pub kind: String,
    pub source: String,
    pub verified: bool,
}

pub struct Store {
    dir: PathBuf,
    docs: Vec<Document>,
    aliases: Vec<Alias>,
}

/// Сводка по коллекции и источнику.
#[derive(Debug)]
pub struct Stats {
    pub collection: String,
    pub source: String,
    pub documents: i64,
    pub chars: i64,
}

const DOCUMENTS: &str = "documents.jsonl";
const ALIASES: &str = "aliases.jsonl";

fn read_lines(path: &Path) -> Result<Vec<Value>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (i, line) in BufReader::new(std::fs::File::open(path)?).lines().enumerate() {
        let line = line?;
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?);
        }
    }
    Ok(out)
}

fn write_lines(path: &Path, rows: impl Iterator<Item = Value>) -> Result<()> {
    let tmp = path.with_extension("jsonl.tmp");
    let mut w = BufWriter::new(std::fs::File::create(&tmp)?);
    for row in rows {
        writeln!(w, "{row}")?;
    }
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn text(v: &Value, key: &str) -> Result<String> {
    v[key].as_str().map(str::to_string).ok_or_else(|| format!("field '{key}' missing").into())
}

fn doc_from(v: &Value) -> Result<Document> {
    Ok(Document {
        collection: text(v, "collection")?,
        source: text(v, "source")?,
        external_id: text(v, "external_id")?,
        title: text(v, "title")?,
        url: v["url"].as_str().map(str::to_string),
        canon: v["canon"].as_bool().ok_or("field 'canon' missing")?,
        lang: text(v, "lang")?,
        metadata: v["metadata"].clone(),
        body: text(v, "body")?,
    })
}

fn doc_to(d: &Document) -> Value {
    json!({
        "collection": d.collection, "source": d.source, "external_id": d.external_id, "title": d.title,
        "url": d.url, "canon": d.canon, "lang": d.lang, "metadata": d.metadata, "body": d.body,
    })
}

fn alias_from(v: &Value) -> Result<Alias> {
    Ok(Alias {
        collection: text(v, "collection")?,
        alias: text(v, "alias")?,
        canonical: text(v, "canonical")?,
        kind: text(v, "kind")?,
        source: text(v, "source")?,
        verified: v["verified"].as_bool().ok_or("field 'verified' missing")?,
    })
}

fn alias_to(a: &Alias) -> Value {
    json!({
        "collection": a.collection, "alias": a.alias, "canonical": a.canonical,
        "kind": a.kind, "source": a.source, "verified": a.verified,
    })
}

impl Store {
    /// Открывает каталог хранилища (создаёт его, если нет).
    pub fn open(dir: impl AsRef<Path>) -> Result<Store> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let docs = read_lines(&dir.join(DOCUMENTS))?.iter().map(doc_from).collect::<Result<_>>()?;
        let aliases = read_lines(&dir.join(ALIASES))?.iter().map(alias_from).collect::<Result<_>>()?;
        Ok(Store { dir, docs, aliases })
    }

    /// Все документы в порядке первой вставки.
    pub fn all_documents(&self) -> &[Document] {
        &self.docs
    }

    /// Документы коллекции в порядке первой вставки.
    pub fn documents<'a>(&'a self, collection: &'a str) -> impl Iterator<Item = &'a Document> + 'a {
        self.docs.iter().filter(move |d| d.collection == collection)
    }

    /// Названия коллекции.
    pub fn aliases_of<'a>(&'a self, collection: &'a str) -> impl Iterator<Item = &'a Alias> + 'a {
        self.aliases.iter().filter(move |a| a.collection == collection)
    }

    fn save_documents(&self) -> Result<()> {
        write_lines(&self.dir.join(DOCUMENTS), self.docs.iter().map(doc_to))
    }

    fn save_aliases(&self) -> Result<()> {
        write_lines(&self.dir.join(ALIASES), self.aliases.iter().map(alias_to))
    }

    /// Вставляет документы или обновляет уже существующие (по коллекции, языку и `external_id`,
    /// на прежнем месте). Возвращает число переданных документов.
    pub fn upsert(&mut self, docs: &[Document]) -> Result<usize> {
        let mut at: std::collections::HashMap<(String, String, String), usize> =
            self.docs.iter().enumerate().map(|(i, d)| ((d.collection.clone(), d.lang.clone(), d.external_id.clone()), i)).collect();
        for d in docs {
            match at.get(&(d.collection.clone(), d.lang.clone(), d.external_id.clone())) {
                Some(&i) => self.docs[i] = d.clone(),
                None => {
                    at.insert((d.collection.clone(), d.lang.clone(), d.external_id.clone()), self.docs.len());
                    self.docs.push(d.clone());
                }
            }
        }
        self.save_documents()?;
        Ok(docs.len())
    }

    /// Проверяет название из вики по нашим данным. У оператора должен совпасть внутренний id
    /// игры и английское имя; у остальных английское название должно встречаться в текстах
    /// целым словом (без учёта регистра).
    /// Есть ли досье оператора с таким английским именем.
    pub fn has_operator(&self, collection: &str, en: &str) -> bool {
        let title = format!("Operator file: {en}");
        self.documents(collection).any(|d| d.title == title)
    }

    pub fn verify_name(&self, collection: &str, n: &crate::wiki::WikiName) -> Result<bool> {
        let en = n.en.to_lowercase();
        Ok(match &n.game_id {
            Some(id) => self.documents(collection).any(|d| {
                d.metadata["char_id"].as_str() == Some(id.as_str())
                    && d.metadata["name"].as_str().is_some_and(|name| name.to_lowercase() == en)
            }),
            None => self.documents(collection).any(|d| has_phrase(&d.title.to_lowercase(), &en) || has_phrase(&d.body.to_lowercase(), &en)),
        })
    }

    /// Заменяет все названия из источника `source` новыми. Возвращает число сохранённых пар.
    pub fn replace_aliases(&mut self, collection: &str, source: &str, names: &[(crate::wiki::WikiName, bool)]) -> Result<usize> {
        self.aliases.retain(|a| !(a.collection == collection && a.source == source));
        let mut n = 0;
        for (name, verified) in names {
            if name.ru == name.en {
                continue; // «Mon3tr» -> «Mon3tr»: заменять нечего
            }
            // та же пара из другого источника: проверенной остаётся, если проверена хоть где-то
            match self.aliases.iter_mut().find(|a| a.collection == collection && a.alias == name.ru && a.canonical == name.en) {
                Some(a) => a.verified |= verified,
                None => self.aliases.push(Alias {
                    collection: collection.into(),
                    alias: name.ru.clone(),
                    canonical: name.en.clone(),
                    kind: name.kind.clone(),
                    source: source.into(),
                    verified: *verified,
                }),
            }
            n += 1;
        }
        self.aliases.sort_by(|a, b| (&a.collection, &a.alias, &a.canonical).cmp(&(&b.collection, &b.alias, &b.canonical)));
        self.save_aliases()?;
        Ok(n)
    }

    /// Названия, где русское или английское содержит `filter` (без учёта регистра):
    /// (название, каноническое, вид, проверено), проверенные первыми.
    pub fn aliases(&self, collection: &str, filter: &str, limit: usize) -> Vec<(String, String, String, bool)> {
        let f = filter.to_lowercase();
        let mut rows: Vec<&Alias> = self
            .aliases_of(collection)
            .filter(|a| a.alias.to_lowercase().contains(&f) || a.canonical.to_lowercase().contains(&f))
            .collect();
        rows.sort_by(|a, b| (!a.verified, &a.kind, &a.alias).cmp(&(!b.verified, &b.kind, &b.alias)));
        rows.into_iter().take(limit).map(|a| (a.alias.clone(), a.canonical.clone(), a.kind.clone(), a.verified)).collect()
    }

    pub fn stats(&self) -> Vec<Stats> {
        let mut by: std::collections::BTreeMap<(&str, &str), (i64, i64)> = Default::default();
        for d in &self.docs {
            let e = by.entry((&d.collection, &d.source)).or_default();
            e.0 += 1;
            e.1 += d.body.chars().count() as i64;
        }
        by.into_iter()
            .map(|((c, s), (n, chars))| Stats { collection: c.into(), source: s.into(), documents: n, chars })
            .collect()
    }

    /// Простой поиск по словам (без учёта регистра): (заголовок, отрывок вокруг первого
    /// совпадения) документов с наибольшим числом вхождений слов запроса.
    /// Настоящий поиск с BM25 — в tl-rag.
    pub fn search(&self, collection: &str, query: &str, limit: usize) -> Vec<(String, String)> {
        let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        let mut scored: Vec<(usize, &Document, String)> = self
            .documents(collection)
            .filter_map(|d| {
                let body = d.body.to_lowercase();
                let n: usize = words.iter().map(|w| body.matches(w.as_str()).count()).sum();
                (n > 0).then_some((n, d, body))
            })
            .collect();
        scored.sort_by_key(|a| std::cmp::Reverse(a.0));
        scored
            .into_iter()
            .take(limit)
            .map(|(_, d, body)| {
                let at = words.iter().filter_map(|w| body.find(w.as_str())).min().unwrap_or(0);
                // отрывок по символам, а не байтам: в тексте есть не-ASCII
                let start = body[..at].chars().count().saturating_sub(60);
                (d.title.clone(), d.body.chars().skip(start).take(200).collect())
            })
            .collect()
    }

    /// Выгружает тексты коллекции одним файлом: корпус для обучения токенизатора и модели.
    /// После каждого документа стоит спецтокен `<|endoftext|>`. Возвращает число документов.
    pub fn export_corpus(&self, collection: &str, out: &mut impl Write) -> Result<usize> {
        self.export_corpus_filtered(collection, None, out)
    }

    /// Выгружает тексты коллекции с фильтрацией по языку (например Some("zh") или Some("en")).
    pub fn export_corpus_filtered(&self, collection: &str, lang: Option<&str>, out: &mut impl Write) -> Result<usize> {
        let mut docs: Vec<&Document> = self.documents(collection)
            .filter(|d| d.canon && lang.map_or(true, |l| d.lang == l))
            .collect();
        docs.sort_by(|a, b| (&a.source, &a.lang, &a.external_id).cmp(&(&b.source, &b.lang, &b.external_id)));
        for d in &docs {
            out.write_all(d.body.as_bytes())?;
            out.write_all(b"<|endoftext|>")?;
        }
        Ok(docs.len())
    }
}

/// `phrase` в `text` целым словом (оба уже в нижнем регистре).
fn has_phrase(text: &str, phrase: &str) -> bool {
    text.match_indices(phrase).any(|(i, _)| {
        let before = text[..i].chars().next_back();
        let after = text[i + phrase.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, body: &str) -> Document {
        Document {
            collection: "c".into(),
            source: "s".into(),
            external_id: id.into(),
            title: id.into(),
            url: None,
            canon: true,
            lang: "en".into(),
            metadata: json!({}),
            body: body.into(),
        }
    }

    #[test]
    fn upsert_keeps_order_and_survives_reopen() {
        let dir = std::env::temp_dir().join(format!("tl-data-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::open(&dir).unwrap();
        st.upsert(&[doc("b", "first\nline"), doc("a", "x")]).unwrap();
        st.upsert(&[doc("b", "changed"), doc("c", "y")]).unwrap();
        let st = Store::open(&dir).unwrap();
        let got: Vec<(&str, &str)> = st.documents("c").map(|d| (d.external_id.as_str(), d.body.as_str())).collect();
        assert_eq!(got, [("b", "changed"), ("a", "x"), ("c", "y")]);
        let mut corpus = Vec::new();
        st.export_corpus("c", &mut corpus).unwrap();
        assert_eq!(String::from_utf8(corpus).unwrap(), "x<|endoftext|>changed<|endoftext|>y<|endoftext|>");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn phrase_is_a_whole_word() {
        assert!(has_phrase("the rhodes island crew", "rhodes island"));
        assert!(!has_phrase("amiyas", "amiya"));
        assert!(has_phrase("ch'en, amiya.", "amiya"));
    }
}

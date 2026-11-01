//! Индекс фрагментов в памяти и поиск по нему с ранжированием BM25.
//!
//! Документы берутся из хранилища tl-data, режутся на фрагменты, и для каждого слова
//! (основы, см. [`crate::text`]) строится обратный список: в каких фрагментах оно есть
//! и сколько раз. Корпус маленький (десятки мегабайт), так что всё живёт в памяти
//! и поиск — микросекунды, без базы данных.
//!
//! BM25 даёт слову вес idf = ln(1 + (N - df + 0.5) / (df + 0.5)), где df — в скольких
//! фрагментах слово встречается, и насыщает вклад частых повторов: в корпусе, где «Doctor»
//! есть почти везде, редкие и важные слова вроде «Babel» не тонут.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::chunk::{chunk_document, ChunkConfig};
use crate::rerank::Reranker;
use crate::Result;

#[derive(Clone, Debug)]
pub struct Hit {
    pub chunk_id: i64,
    pub title: String,
    pub canon: bool,
    pub text: String,
    pub score: f32,
}

/// Сколько кандидатов BM25 отдавать на переранжирование.
pub const RERANK_CANDIDATES: i64 = 12;
/// BM25: насыщение частоты слова и влияние длины фрагмента.
const K1: f64 = 1.2;
const B: f64 = 0.75;

struct DocInfo {
    title: String,
    canon: bool,
    external_id: String,
    /// Номер первого фрагмента документа.
    first_chunk: usize,
}

struct Chunk {
    doc: usize,
    text: String,
    /// Текст в нижнем регистре — для дословного поиска цитат.
    lower: String,
    n_words: u32,
}

struct Term {
    idf: f64,
    /// (фрагмент, сколько раз слово в нём) по возрастанию фрагмента.
    postings: Vec<(u32, u32)>,
}

/// Векторный семантический индекс фрагментов: плотные L2-нормализованные эмбеддинги.
#[derive(Clone, Debug, Default)]
pub struct SemanticIndex {
    pub dim: usize,
    pub vectors: Vec<f32>,
}

impl SemanticIndex {
    pub fn new(dim: usize, vectors: Vec<f32>) -> Self {
        assert!(dim > 0 && vectors.len().is_multiple_of(dim), "vectors length {} not divisible by dim {dim}", vectors.len());
        Self { dim, vectors }
    }

    pub fn num_chunks(&self) -> usize {
        self.vectors.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Косинусная близость (скалярное произведение L2-нормализованных векторов) между запросом и фрагментом.
    pub fn score(&self, query_vec: &[f32], chunk_id: usize) -> f32 {
        if chunk_id >= self.num_chunks() || query_vec.len() != self.dim {
            return 0.0;
        }
        let base = chunk_id * self.dim;
        let v = &self.vectors[base..base + self.dim];
        query_vec.iter().zip(v).map(|(&a, &b)| a * b).sum()
    }

    /// Поиск top-K фрагментов по плотной косинусной близости.
    pub fn search(&self, query_vec: &[f32], limit: usize) -> Vec<(usize, f32)> {
        if query_vec.len() != self.dim || self.num_chunks() == 0 {
            return Vec::new();
        }
        let mut scores: Vec<(usize, f32)> = (0..self.num_chunks())
            .map(|id| (id, self.score(query_vec, id)))
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(limit);
        scores
    }

    /// Сохранение в бинарный файл .tlsv
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"TLSV")?;
        w.write_all(&(self.dim as u32).to_le_bytes())?;
        w.write_all(&(self.num_chunks() as u32).to_le_bytes())?;
        for &x in &self.vectors {
            w.write_all(&x.to_le_bytes())?;
        }
        w.flush()
    }

    /// Загрузка из бинарного файла .tlsv
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"TLSV" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad TLSV magic"));
        }
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let dim = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let num_chunks = u32::from_le_bytes(b4) as usize;
        let mut vectors = vec![0.0f32; num_chunks * dim];
        for v in &mut vectors {
            r.read_exact(&mut b4)?;
            *v = f32::from_le_bytes(b4);
        }
        Ok(Self { dim, vectors })
    }
}

/// Проиндексированная коллекция. Только для чтения: её можно делить между потоками.
pub struct Collection {
    docs: Vec<DocInfo>,
    chunks: Vec<Chunk>,
    terms: HashMap<String, Term>,
    avg_words: f64,
    /// Имена из названий досье «Operator file: X», длинные первыми.
    operators: Vec<String>,
    /// Полные названия сцен «Событие — Сцена» в порядке `external_id`.
    scenes: Vec<String>,
    by_title: HashMap<String, Vec<usize>>,
    pub semantic: Option<Arc<SemanticIndex>>,
}

impl Collection {
    /// Режет документы на фрагменты и строит обратный индекс.
    pub fn build<'a>(docs: impl Iterator<Item = &'a tl_data::Document>, cfg: &ChunkConfig) -> Collection {
        let mut infos = Vec::new();
        let mut chunks = Vec::new();
        let mut story: Vec<(String, String)> = Vec::new();
        for d in docs {
            if d.metadata["kind"].as_str() == Some("story") {
                story.push((d.external_id.clone(), d.title.clone()));
            }
            infos.push(DocInfo { title: d.title.clone(), canon: d.canon, external_id: d.external_id.clone(), first_chunk: chunks.len() });
            for text in chunk_document(&d.title, &d.body, cfg) {
                let n_words = text.split_whitespace().count() as u32;
                chunks.push(Chunk { doc: infos.len() - 1, lower: text.to_lowercase(), text, n_words });
            }
        }
        // обратный индекс: фрагменты режутся по потокам (ограничено min(2), чтобы избежать OOM на больших корпусах)
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(2);
        let per = chunks.len().div_ceil(threads.max(1)).max(1);
        let parts: Vec<HashMap<String, Vec<(u32, u32)>>> = std::thread::scope(|s| {
            let workers: Vec<_> = chunks
                .chunks(per)
                .enumerate()
                .map(|(p, part)| {
                    s.spawn(move || {
                        let mut map: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
                        for (j, c) in part.iter().enumerate() {
                            let mut tf: HashMap<String, u32> = HashMap::new();
                            for t in crate::text::terms(&c.text) {
                                *tf.entry(t).or_default() += 1;
                            }
                            for (t, n) in tf {
                                map.entry(t).or_default().push(((p * per + j) as u32, n));
                            }
                        }
                        map
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().expect("index thread panicked")).collect()
        });
        let mut lists: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        for part in parts {
            for (t, mut l) in part {
                lists.entry(t).or_default().append(&mut l);
            }
        }
        let n = chunks.len() as f64;
        let terms = lists
            .into_iter()
            .map(|(t, postings)| {
                let df = postings.len() as f64;
                (t, Term { idf: (1.0 + (n - df + 0.5) / (df + 0.5)).ln(), postings })
            })
            .collect();
        let avg_words = if chunks.is_empty() { 1.0 } else { chunks.iter().map(|c| c.n_words as f64).sum::<f64>() / n };

        // имена, у кого есть досье: операторы и персонажи с карточкой (биография с вики)
        let mut operators: Vec<String> = infos
            .iter()
            .filter_map(|d| d.title.strip_prefix(OPERATOR_FILE).or_else(|| d.title.strip_prefix(CHARACTER)))
            .map(str::to_string)
            .collect();
        operators.sort();
        operators.dedup();
        operators.sort_by_key(|n| std::cmp::Reverse(n.len()));
        story.sort();
        let mut by_title: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, d) in infos.iter().enumerate() {
            by_title.entry(d.title.clone()).or_default().push(i);
        }
        Collection {
            docs: infos,
            chunks,
            terms,
            avg_words,
            operators,
            scenes: story.into_iter().map(|(_, t)| t).collect(),
            by_title,
            semantic: None,
        }
    }

    pub fn set_semantic(&mut self, semantic: Option<SemanticIndex>) {
        self.semantic = semantic.map(Arc::new);
    }

    pub fn chunk_texts(&self) -> Vec<&str> {
        self.chunks.iter().map(|c| c.text.as_str()).collect()
    }

    pub fn n_docs(&self) -> usize {
        self.docs.len()
    }

    pub fn n_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn operator_names(&self) -> &[String] {
        &self.operators
    }

    pub fn scene_titles(&self) -> &[String] {
        &self.scenes
    }

    fn hit(&self, chunk: usize, score: f32) -> Hit {
        let c = &self.chunks[chunk];
        let d = &self.docs[c.doc];
        Hit { chunk_id: chunk as i64, title: d.title.clone(), canon: d.canon, text: c.text.clone(), score }
    }

    /// BM25 по фрагментам, где есть хотя бы одно слово запроса; `docs` — только эти документы.
    /// Порядок — по оценке, при равенстве — по номеру фрагмента.
    fn bm25(&self, query: &str, limit: usize, docs: Option<&HashSet<usize>>) -> Vec<Hit> {
        let mut words = crate::text::terms(query);
        words.sort();
        words.dedup();
        let mut scores: HashMap<u32, f64> = HashMap::new();
        for w in &words {
            let Some(term) = self.terms.get(w) else { continue };
            for &(chunk, tf) in &term.postings {
                let c = &self.chunks[chunk as usize];
                if docs.is_some_and(|ds| !ds.contains(&c.doc)) {
                    continue;
                }
                let tf = tf as f64;
                let norm = 1.0 - B + B * c.n_words as f64 / self.avg_words;
                *scores.entry(chunk).or_default() += term.idf * tf * (K1 + 1.0) / (tf + K1 * norm);
            }
        }
        let mut ranked: Vec<(u32, f32)> = scores.into_iter().map(|(c, s)| (c, s as f32)).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.into_iter().take(limit).map(|(c, s)| self.hit(c as usize, s)).collect()
    }

    /// Поиск: BM25, а с переранжированием — лучшие `limit` из [`RERANK_CANDIDATES`] кандидатов.
    pub fn search(&self, query: &str, limit: usize, reranker: Option<&Reranker>) -> Vec<Hit> {
        let Some(reranker) = reranker else { return self.search_bm25(query, limit) };
        let candidates = self.search_bm25(query, limit.max(RERANK_CANDIDATES as usize));
        let mut hits = reranker.rerank(query, &self.operators, candidates);
        hits.truncate(limit);
        self.summary_first(&mut hits);
        hits
    }

    /// Гибридный поиск (Neural Hybrid RAG): слияние BM25 и плотного векторного поиска через RRF (Reciprocal Rank Fusion).
    pub fn search_hybrid(&self, query: &str, query_vec: Option<&[f32]>, limit: usize, reranker: Option<&Reranker>) -> Vec<Hit> {
        let Some(sem) = &self.semantic else {
            return self.search(query, limit, reranker);
        };
        let Some(q_vec) = query_vec else {
            return self.search(query, limit, reranker);
        };
        let pool = limit.max(RERANK_CANDIDATES as usize * 2);
        let bm25_hits = self.search_bm25(query, pool);
        let dense_hits = sem.search(q_vec, pool);

        let bm25_ids: Vec<usize> = bm25_hits.iter().map(|h| h.chunk_id as usize).collect();
        let dense_ids: Vec<usize> = dense_hits.iter().map(|&(cid, _)| cid).collect();
        let fused = reciprocal_rank_fusion(&[(&bm25_ids, 1.0), (&dense_ids, 1.0)], 60.0);
        let candidates: Vec<Hit> = fused
            .into_iter()
            .take(limit.max(RERANK_CANDIDATES as usize))
            .map(|(cid, s)| self.hit(cid, s))
            .collect();

        let mut hits = if let Some(reranker) = reranker {
            reranker.rerank(query, &self.operators, candidates)
        } else {
            candidates
        };
        hits.truncate(limit);
        self.summary_first(&mut hits);
        hits
    }

    /// Трёхсторонний гибридный поиск (BM25 + Dense + Lore Graph Multi-hop) через RRF.
    /// Объединяет ключевые слова, семантический вектор и граф взаимосвязей персонажей/фракций.
    pub fn search_graph_rrf(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        limit: usize,
        reranker: Option<&Reranker>,
    ) -> Vec<Hit> {
        let pool = limit.max(RERANK_CANDIDATES as usize * 2);
        let bm25_hits = self.search_bm25(query, pool);
        let bm25_ids: Vec<usize> = bm25_hits.iter().map(|h| h.chunk_id as usize).collect();

        let mut rankings: Vec<(Vec<usize>, f32)> = vec![(bm25_ids, 1.0)];

        if let (Some(sem), Some(q_vec)) = (&self.semantic, query_vec) {
            let dense_hits = sem.search(q_vec, pool);
            let dense_ids: Vec<usize> = dense_hits.iter().map(|&(cid, _)| cid).collect();
            rankings.push((dense_ids, 1.0));
        }

        // Графовое расширение: находим упоминания сущностей и их соседей по Lore Graph
        let names = find_names(query, &self.operators);
        let mut graph_chunk_ids = Vec::new();
        for name in &names {
            let related = crate::graph::CANONICAL_GRAPH.get_all_neighbors(name);
            for rel_entity in related {
                for prefix in [OPERATOR_FILE, CHARACTER] {
                    let title = format!("{prefix}{rel_entity}");
                    if let Some(docs) = self.by_title.get(&title) {
                        for &d in docs {
                            let c = self.docs[d].first_chunk;
                            if !graph_chunk_ids.contains(&c) {
                                graph_chunk_ids.push(c);
                            }
                        }
                    }
                }
            }
        }
        if !graph_chunk_ids.is_empty() {
            rankings.push((graph_chunk_ids, 0.75));
        }

        let ref_rankings: Vec<(&[usize], f32)> = rankings.iter().map(|(ids, w)| (ids.as_slice(), *w)).collect();
        let fused = reciprocal_rank_fusion(&ref_rankings, 60.0);

        let candidates: Vec<Hit> = fused
            .into_iter()
            .take(limit.max(RERANK_CANDIDATES as usize))
            .map(|(cid, s)| self.hit(cid, s))
            .collect();

        let mut hits = if let Some(reranker) = reranker {
            reranker.rerank(query, &self.operators, candidates)
        } else {
            candidates
        };
        hits.truncate(limit);
        self.summary_first(&mut hits);
        hits
    }

    /// Первый кусок модуля или врага (там описание) — раньше остальных кусков того же документа:
    /// модель обучена отвечать по нему.
    fn summary_first(&self, hits: &mut [Hit]) {
        for i in 0..hits.len() {
            let doc = &self.docs[self.chunks[hits[i].chunk_id as usize].doc];
            if !(doc.title.starts_with(MODULE) || doc.title.starts_with(ENEMY)) || hits[i].chunk_id as usize != doc.first_chunk {
                continue;
            }
            if let Some(j) = (0..i).find(|&j| hits[j].title == hits[i].title) {
                hits[j..=i].rotate_right(1);
            }
        }
    }

    /// Чистый BM25 с подсказками: сначала первый фрагмент названной сцены, потом фрагменты
    /// досье названных операторов, потом куски с дословной цитатой, потом остальное.
    pub fn search_bm25(&self, query: &str, limit: usize) -> Vec<Hit> {
        let mut hits: Vec<Hit> = Vec::new();
        let push = |hits: &mut Vec<Hit>, h: Hit| {
            if hits.len() < limit && !hits.iter().any(|x| x.chunk_id == h.chunk_id) {
                hits.push(h);
            }
        };
        // названная в вопросе сцена — её первый кусок: там краткое содержание, а BM25
        // по словам названия поднимает любые куски сцены, часто без него
        let mut scenes: Vec<usize> = match_scenes(query, &self.scenes)
            .iter()
            .flat_map(|t| self.by_title.get(t).into_iter().flatten().copied())
            .collect();
        scenes.sort_by(|&a, &b| self.docs[a].external_id.cmp(&self.docs[b].external_id));
        for d in scenes {
            push(&mut hits, self.hit(self.docs[d].first_chunk, 0.0));
        }
        // имя оператора или персонажа — лучшие фрагменты его досье, потом карточки: иначе имя
        // тонет в десятках сцен, где персонаж просто говорит, и досье не попадает даже в первую
        // шестёрку. Досье и карточка — по отдельности: длинная карточка с вики, где имя на каждой
        // строке, иначе вытеснила бы досье из игры (а класс, рост, раса — только в нём)
        // Навыки и таланты — по одному лучшему фрагменту: там же строка [Faction]
        let names = find_names(query, &self.operators);
        for (prefix, per_name) in [(OPERATOR_FILE, ENTITY_CHUNKS), (CHARACTER, ENTITY_CHUNKS), (SKILLS, 1)] {
            let docs: HashSet<usize> = names
                .iter()
                .flat_map(|n| self.by_title.get(&format!("{prefix}{n}")).into_iter().flatten().copied())
                .collect();
            if docs.is_empty() {
                continue;
            }
            for h in self.bm25(query, (per_name * names.len()).min(limit), Some(&docs)) {
                push(&mut hits, h);
            }
        }
        let bm25 = self.bm25(query, limit, None);
        // у найденных по названию и по цитате — оценка лучшего из BM25
        let best = bm25.first().map_or(0.0, |h| h.score);
        hits.iter_mut().filter(|h| h.score == 0.0).for_each(|h| h.score = best);
        // цитата в вопросе — куски, где она есть дословно (без учёта регистра)
        if let Some(quote) = crate::rerank::quoted(query).filter(|q| q.split_whitespace().count() >= 3) {
            let quote = quote.trim().to_lowercase();
            let found = self.chunks.iter().enumerate().filter(|(_, c)| c.lower.contains(&quote)).take(QUOTE_CHUNKS);
            for (i, _) in found.collect::<Vec<_>>() {
                push(&mut hits, self.hit(i, best));
            }
        }
        for h in bm25 {
            // у модуля и врага суть — в первом предложении описания, а BM25 по названию находит
            // любые куски: первый кусок документа — перед ними
            let doc = &self.docs[self.chunks[h.chunk_id as usize].doc];
            if (doc.title.starts_with(MODULE) || doc.title.starts_with(ENEMY)) && doc.first_chunk != h.chunk_id as usize {
                push(&mut hits, self.hit(doc.first_chunk, h.score));
            }
            push(&mut hits, h);
        }
        hits
    }
}

/// Хранилище документов и построенные по нему индексы коллекций.
pub struct Index {
    dir: PathBuf,
    store: tl_data::Store,
    collections: HashMap<String, Arc<Collection>>,
    /// Переранжирование кандидатов BM25 (см. [`crate::rerank`]); без него — чистый BM25.
    reranker: Option<Reranker>,
}

impl Index {
    /// Открывает хранилище tl-data в каталоге `dir`. Индекс коллекции строится при первом поиске.
    pub fn open(dir: impl AsRef<Path>) -> Result<Index> {
        let dir = dir.as_ref().to_path_buf();
        let store = tl_data::Store::open(&dir)?;
        Ok(Index { dir, store, collections: HashMap::new(), reranker: None })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn store(&self) -> &tl_data::Store {
        &self.store
    }

    /// Строит индекс коллекции заново (и подгружает {collection}.tlsv при наличии).
    pub fn rebuild(&mut self, collection: &str, cfg: &ChunkConfig) -> Arc<Collection> {
        let mut col = Collection::build(self.store.documents(collection), cfg);
        let tlsv_path = self.dir.join(format!("{collection}.tlsv"));
        if tlsv_path.exists() {
            if let Ok(sem) = SemanticIndex::load(&tlsv_path) {
                if sem.num_chunks() == col.n_chunks() {
                    col.set_semantic(Some(sem));
                }
            }
        }
        let c = Arc::new(col);
        self.collections.insert(collection.to_string(), c.clone());
        c
    }

    /// Индекс коллекции (строится при первом обращении).
    pub fn collection(&mut self, collection: &str) -> Arc<Collection> {
        match self.collections.get(collection) {
            Some(c) => c.clone(),
            None => self.rebuild(collection, &ChunkConfig::default()),
        }
    }

    /// Проверенные русские названия коллекции (`tl-data aliases`).
    pub fn names(&mut self, collection: &str) -> Result<crate::names::Names> {
        let pairs = self.store.aliases_of(collection).filter(|a| a.verified).map(|a| (a.alias.clone(), a.canonical.clone()));
        Ok(crate::names::Names::new(pairs.collect::<Vec<_>>()))
    }

    /// Канонические документы коллекции по `external_id` (для генерации обучающих пар).
    pub fn documents(&mut self, collection: &str) -> Result<Vec<crate::qa::Doc>> {
        let mut docs: Vec<&tl_data::Document> = self.store.documents(collection).filter(|d| d.canon).collect();
        docs.sort_by(|a, b| a.external_id.cmp(&b.external_id));
        Ok(docs
            .into_iter()
            .map(|d| crate::qa::Doc {
                title: d.title.clone(),
                kind: d.metadata["kind"].as_str().unwrap_or("").to_string(),
                body: d.body.clone(),
            })
            .collect())
    }

    pub fn set_reranker(&mut self, reranker: Option<Reranker>) {
        self.reranker = reranker;
    }

    pub fn has_reranker(&self) -> bool {
        self.reranker.is_some()
    }

    /// Поиск: BM25, а с переранжированием — лучшие `limit` из [`RERANK_CANDIDATES`] кандидатов.
    pub fn search(&mut self, collection: &str, query: &str, limit: i64) -> Result<Vec<Hit>> {
        let c = self.collection(collection);
        Ok(c.search(query, limit.max(0) as usize, self.reranker.as_ref()))
    }

    /// Гибридный поиск: BM25 + плотный семантический поиск через RRF.
    pub fn search_hybrid(&mut self, collection: &str, query: &str, query_vec: Option<&[f32]>, limit: i64) -> Result<Vec<Hit>> {
        let c = self.collection(collection);
        Ok(c.search_hybrid(query, query_vec, limit.max(0) as usize, self.reranker.as_ref()))
    }

    /// Чистый BM25 (с подсказками по сценам, именам и цитатам), без переранжирования.
    pub fn search_bm25(&mut self, collection: &str, query: &str, limit: i64) -> Result<Vec<Hit>> {
        Ok(self.collection(collection).search_bm25(query, limit.max(0) as usize))
    }

    /// Имена из названий досье «Operator file: X», длинные первыми.
    pub fn operator_names(&mut self, collection: &str) -> Result<Vec<String>> {
        Ok(self.collection(collection).operator_names().to_vec())
    }

    /// Полные названия сцен «Событие — Сцена» в порядке документов.
    pub fn scene_titles(&mut self, collection: &str) -> Result<Vec<String>> {
        Ok(self.collection(collection).scene_titles().to_vec())
    }
}

/// Много поисков сразу в `threads` потоках над одним индексом. Повторяющиеся запросы
/// выполняются один раз. Прогресс печатается в stderr. С `rerank` (путь к ранжировщику)
/// найденное переранжируется.
pub fn search_many(
    index: &mut Index,
    collection: &str,
    queries: &[String],
    limit: i64,
    threads: usize,
    rerank: Option<&str>,
) -> Result<HashMap<String, Vec<Hit>>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let coll = index.collection(collection);
    let reranker = rerank.map(Reranker::load).transpose()?;
    let mut unique: Vec<&String> = queries.iter().collect();
    unique.sort();
    unique.dedup();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    let parts: Vec<Vec<(String, Vec<Hit>)>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(q) = unique.get(i) else { return out };
                        out.push(((*q).clone(), coll.search(q, limit.max(0) as usize, reranker.as_ref())));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_multiple_of(5000) || n == unique.len() {
                            eprintln!("search: {n}/{} ({:.1}s)", unique.len(), t0.elapsed().as_secs_f64());
                        }
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().expect("search thread panicked")).collect()
    });
    Ok(parts.into_iter().flatten().collect())
}

/// Вычисляет Reciprocal Rank Fusion (RRF) по набору ранжированных списков с весами.
/// RRF(d) = sum_r ( w_r / (k + rank_r(d)) )
pub fn reciprocal_rank_fusion(rankings: &[(&[usize], f32)], k: f32) -> Vec<(usize, f32)> {
    let mut scores: HashMap<usize, f32> = HashMap::new();
    for &(items, weight) in rankings {
        for (rank, &item) in items.iter().enumerate() {
            *scores.entry(item).or_default() += weight / (k + rank as f32);
        }
    }
    let mut result: Vec<(usize, f32)> = scores.into_iter().collect();
    result.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    result
}

const OPERATOR_FILE: &str = "Operator file: ";
/// Карточка персонажа (биография с вики, `tl-data wiki-characters`) — тоже досье.
const CHARACTER: &str = "Character: ";
/// Описание модуля и врага: суть — в начале.
const MODULE: &str = "Module: ";
const ENEMY: &str = "Enemy: ";
/// Навыки, таланты и фракция оператора.
const SKILLS: &str = "Skills and talents: ";
/// Сколько сцен брать по одному названию («0-1» — это и Before, и After Operation).
const SCENE_DOCS: usize = 2;

/// Сцены (полные названия из `titles`), названные в вопросе. Полное короткое название
/// («IW-9 Sui-Xiang (Before Operation)») находится в любом вопросе; без части в скобках
/// («1-7 The Tyrant») или один код («0-1») — только в вопросе о сцене, иначе «Azure»
/// или «Belonging» находились бы в вопросах совсем не про сцены.
#[allow(clippy::type_complexity)]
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
const QUOTE_CHUNKS: usize = 3;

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

    #[test]
    fn semantic_index_scores_and_roundtrips() {
        let dim = 4;
        // 3 вектора размерности 4
        let v0 = vec![1.0, 0.0, 0.0, 0.0];
        let v1 = vec![0.0, 1.0, 0.0, 0.0];
        let v2 = vec![0.5, 0.5, 0.5, 0.5];
        let mut all = Vec::new();
        all.extend_from_slice(&v0);
        all.extend_from_slice(&v1);
        all.extend_from_slice(&v2);

        let sem = SemanticIndex::new(dim, all);
        assert_eq!(sem.num_chunks(), 3);

        let q = vec![1.0, 0.0, 0.0, 0.0];
        let scores = sem.search(&q, 3);
        assert_eq!(scores[0].0, 0); // chunk 0 has score 1.0
        assert!((scores[0].1 - 1.0).abs() < 1e-6);
        assert_eq!(scores[1].0, 2); // chunk 2 has score 0.5
        assert!((scores[1].1 - 0.5).abs() < 1e-6);

        // Тест сохранения и загрузки
        let tmp = std::env::temp_dir().join("test_semantic.tlsv");
        sem.save(&tmp).unwrap();
        let loaded = SemanticIndex::load(&tmp).unwrap();
        assert_eq!(loaded.dim, sem.dim);
        assert_eq!(loaded.vectors, sem.vectors);
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn test_reciprocal_rank_fusion() {
        // Список 1: [10, 20, 30]
        // Список 2: [20, 10, 40]
        let list1 = vec![10, 20, 30];
        let list2 = vec![20, 10, 40];
        let fused = reciprocal_rank_fusion(&[(&list1, 1.0), (&list2, 1.0)], 60.0);

        // 10 и 20 оба имеют rank 0 и rank 1 в разных списках: одинаковый суммарный скор
        // 1/(60+0) + 1/(60+1) = 1/60 + 1/61
        assert_eq!(fused[0].0, 10);
        assert_eq!(fused[1].0, 20);
        assert!((fused[0].1 - fused[1].1).abs() < 1e-6);

        // 30 имеет rank 2 в списке 1 (1/(60+2))
        // 40 имеет rank 2 в списке 2 (1/(60+2))
        assert_eq!(fused[2].0, 30);
        assert_eq!(fused[3].0, 40);
        assert!((fused[2].1 - fused[3].1).abs() < 1e-6);
    }
}

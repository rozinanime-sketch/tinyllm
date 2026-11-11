//! CLI: индексация, поиск и вопросы по лору.
//!
//!   tl-rag index [коллекция]
//!   tl-rag search <запрос...>
//!   tl-rag make-qa [каталог]
//!   tl-rag eval [вопросы.jsonl] [--verbose true]
//!   tl-rag ask <вопрос...> [--dry-run] [--k N] [--collection C] [--llm-url URL] [--llm-model M]
//!
//! Хранилище документов — каталог TL_STORE (по умолчанию data/store, его наполняет tl-data).
//! Отвечает своя модель (TL_MODEL, TL_TOKENIZER) или, с `--backend openai`, внешняя LLM:
//! TL_LLM_URL (http://localhost:11434/v1, это Ollama), TL_LLM_MODEL (qwen2.5:3b), TL_LLM_API_KEY.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use tl_rag::{
    expand_query, lore_eval, needs_translation, own::select_sources, qa, translate_query, Answerer, ChunkConfig, ExternalLlm, Index, OpenAiCompatible,
    OwnModel, Result,
};

const DEFAULT_STORE: &str = "data/store";
const USAGE: &str = "usage:
  tl-rag mcp [--collection C]           runs MCP (Model Context Protocol) server over stdio
  tl-rag index [collection=arknights]   builds the search index and prints its size
  tl-rag search <query...> [--collection C] [--k N]
  tl-rag ask <question...> [--dry-run] [--show-prompt] [--k N (6)] [--collection C]
      --backend own|openai (own)
      own:    --model M.tlm (data/models/sft/best.tlm)  --tokenizer T.bpe (data/models/arknights-ru-4k.bpe)
      openai: --llm-url URL  --llm-model M
  tl-rag eval [questions=data/eval/lore.jsonl] [--verbose true] [--gpu true]   whole path question -> search -> own model
      (--gpu: the model answers on the GPU, in batches)
  tl-rag train-rerank [out=data/models/rerank.tlb] [--threads N (10)]   reranker of search results (gradient boosting)
      ask/eval/make-qa use data/models/rerank.tlb if it exists; --rerank PATH|off to choose
  tl-rag dump-search <out.tsv> [--k N] [--from old.tsv]   search results for the eval questions and every 4th
      generator draft, or for the queries of an earlier dump (to compare search implementations)
  tl-rag translate <question> | translate-eval <pairs.jsonl> [--verbose true]   the RU->EN question
      translator alone (data/models/translate.tlm or TL_TRANSLATOR): one question, or held-out pairs
      with exact match and word F1
  tl-rag dump-translate <out.tsv>   russian questions of the generator and the same in English
      (question, english, kind, entity): pairs for the translator
  tl-rag train-gate [out=data/models/gate.tlb] [--threads N (10)] [--dump DIR] (also train-rerank: --dump DIR
      writes the boosting data as CSV, to compare with other libraries)   classifier «is the answer in the sources»
      (gradient boosting); eval/ask/tl-web use data/models/gate.tlb if it exists (TL_GATE=off to disable)
  tl-rag leaks <pairs.jsonl>   prompt features that give away the answer without reading the question (shortcuts)
  tl-rag make-qa [out_dir=data/sft] [--sources N (3)] [--synthetic N (0)]   training pairs for the own model (train.jsonl, eval.jsonl)
      --ru-as-en true    russian questions as the translator gives them: «[ru] What is Amiya's race?»
                         (answers stay russian; also for train-rerank / train-gate)
      --retrieved F (0)  share of pairs whose sources come from the real search, as when answering
                         (needs --tokenizer and --ctx N (512) of the model: sources are cut to fit it;
                         --threads N (10) parallel searches)
      --negatives F (0.1)  share of them where the chunks with the answer are removed from the search
                         results: the right answer is «no answer», with plausible sources";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            let mut cause = e.source();
            while let Some(c) = cause {
                eprintln!("  caused by: {c}");
                cause = c.source();
            }
            ExitCode::FAILURE
        }
    }
}

/// Выдача поиска по строке на запрос: запрос, затем куски «документ|начало текста»
/// (id кусков у разных реализаций свои).
fn write_dump(path: &str, found: &std::collections::HashMap<String, Vec<tl_rag::Hit>>) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    let mut keys: Vec<&String> = found.keys().collect();
    keys.sort();
    for q in keys {
        let hits: Vec<String> = found[q]
            .iter()
            .map(|h| format!("{}|{}", h.title, h.text.lines().nth(1).unwrap_or("").chars().take(40).collect::<String>()))
            .collect();
        writeln!(out, "{q}\t{}", hits.join("\t"))?;
    }
    out.flush()?;
    Ok(())
}

/// Данные бустинга в CSV (для сравнения с другими библиотеками): группа, метка, признаки и,
/// если дана модель, её оценка. Группа — вопрос (у ранжировщика) или номер строки.
fn dump_dataset(dir: &str, name: &str, d: &tl_boost::Dataset, model: Option<&tl_boost::Model>) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut out = BufWriter::new(File::create(format!("{dir}/{name}.csv"))?);
    let mut group = Vec::with_capacity(d.n());
    if d.groups.is_empty() {
        group.extend(0..d.n());
    } else {
        for (g, &len) in d.groups.iter().enumerate() {
            group.extend(std::iter::repeat_n(g, len));
        }
    }
    for (i, &g) in group.iter().enumerate().take(d.n()) {
        let row = d.row(i);
        let feats: Vec<String> = row.iter().map(|x| x.to_string()).collect();
        let score = model.map(|m| format!(",{}", m.predict(row))).unwrap_or_default();
        writeln!(out, "{g},{},{}{score}", d.y[i], feats.join(","))?;
    }
    out.flush()?;
    Ok(())
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn run(args: Vec<String>) -> Result<()> {
    // флаги: --dry-run без значения, остальные --ключ значение; всё прочее — слова запроса
    let mut words = Vec::new();
    let mut dry_run = false;
    let mut show_prompt = false;
    let mut backend = env_or("TL_BACKEND", "own");
    let mut model_path = env_or("TL_MODEL", "data/models/sft/best.tlm");
    let mut tokenizer_path = env_or("TL_TOKENIZER", "data/models/arknights-ru-4k.bpe");
    let mut custom_tokenizer = std::env::var("TL_TOKENIZER").is_ok();
    let mut k: i64 = 6;
    let mut qa_cfg = qa::QaConfig::default();
    let mut verbose = false;
    let mut collection = "arknights".to_string();
    let mut retrieved = 0.0f32;
    let mut negatives = 0.1f32;
    let mut ctx = 512usize;
    let mut threads = 10usize;
    let mut rerank_path: Option<String> = None;
    let mut from_file: Option<String> = None;
    let mut dump_dir: Option<String> = None;
    let mut gpu = false;
    let mut llm_url = env_or("TL_LLM_URL", "http://localhost:11434/v1");
    let mut llm_model = env_or("TL_LLM_MODEL", "qwen2.5:3b");
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--dry-run" => dry_run = true,
            "--show-prompt" => show_prompt = true,
            "--backend" => backend = value("--backend")?,
            "--model" => model_path = value("--model")?,
            "--tokenizer" => {
                tokenizer_path = value("--tokenizer")?;
                custom_tokenizer = true;
            }
            "--k" => k = value("--k")?.parse().map_err(|_| "bad --k")?,
            "--synthetic" => qa_cfg.synthetic = value("--synthetic")?.parse().map_err(|_| "bad --synthetic")?,
            "--ru-as-en" => qa_cfg.ru_as_en = value("--ru-as-en")?.parse().map_err(|_| "bad --ru-as-en (true or false)")?,
            "--verbose" => verbose = value("--verbose")?.parse().map_err(|_| "bad --verbose (true or false)")?,
            "--sources" => qa_cfg.n_sources = value("--sources")?.parse().ok().filter(|&n| n >= 1).ok_or("bad --sources")?,
            "--collection" => collection = value("--collection")?,
            "--negatives" => negatives = value("--negatives")?.parse().ok().filter(|f| (0.0..=1.0).contains(f)).ok_or("bad --negatives (0..1)")?,
            "--retrieved" => retrieved = value("--retrieved")?.parse().ok().filter(|f| (0.0..=1.0).contains(f)).ok_or("bad --retrieved (0..1)")?,
            "--ctx" => ctx = value("--ctx")?.parse().map_err(|_| "bad --ctx")?,
            "--rerank" => rerank_path = Some(value("--rerank")?),
            "--from" => from_file = Some(value("--from")?),
            "--dump" => dump_dir = Some(value("--dump")?),
            "--gpu" => gpu = value("--gpu")?.parse().map_err(|_| "bad --gpu (true or false)")?,
            "--threads" => threads = value("--threads")?.parse().map_err(|_| "bad --threads")?,
            "--llm-url" => llm_url = value("--llm-url")?,
            "--llm-model" => llm_model = value("--llm-model")?,
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}").into()),
            _ => words.push(a),
        }
    }
    let Some((cmd, rest)) = words.split_first() else { return Err(USAGE.into()) };
    let text = rest.join(" ");
    let mut index = Index::open(env_or("TL_STORE", DEFAULT_STORE))?;
    // переранжирование найденного: по умолчанию — обученный ранжировщик, если он есть
    let rerank_path: Option<String> = match rerank_path.as_deref() {
        Some("off") => None,
        Some(path) => Some(path.to_string()),
        None if cmd.as_str() == "train-rerank" => None,
        None => tl_rag::rerank::default_path(),
    };
    if let Some(path) = &rerank_path {
        index.set_reranker(Some(tl_rag::rerank::Reranker::load(path)?));
    }

    match cmd.as_str() {
        "mcp" => {
            let store = env_or("TL_STORE", DEFAULT_STORE);
            tl_rag::mcp::run_mcp_server(&store, &collection)?;
        }
        "index" => {
            let coll = if text.is_empty() { collection } else { text };
            let t0 = Instant::now();
            let c = index.rebuild(&coll, &ChunkConfig::default());
            println!("{coll}: {} documents -> {} chunks in {:.1}s", c.n_docs(), c.n_chunks(), t0.elapsed().as_secs_f32());
        }
        "search" if !text.is_empty() => {
            for (i, h) in index.search(&collection, &text, k)?.iter().enumerate() {
                let body: String = h.text.lines().skip(1).collect::<Vec<_>>().join(" ");
                let snippet: String = body.chars().take(240).collect();
                println!("[{}] {:.2}  {}\n    {snippet}...\n", i + 1, h.score, h.title);
            }
        }
        "ask" if !text.is_empty() => {
            let openai = || OpenAiCompatible {
                base_url: llm_url.clone(),
                model: llm_model.clone(),
                api_key: std::env::var("TL_LLM_API_KEY").ok(),
                temperature: 0.2,
            };
            let answerer: Box<dyn Answerer> = match backend.as_str() {
                "own" => {
                    let mut m = if custom_tokenizer {
                        OwnModel::load(&model_path, &tokenizer_path)?
                    } else {
                        OwnModel::load_auto(&model_path).or_else(|_| OwnModel::load(&model_path, &tokenizer_path))?
                    };
                    m.gate = tl_rag::gate::AnswerGate::load_default(index.operator_names(&collection)?);
                    Box::new(m)
                }
                "openai" => Box::new(ExternalLlm(openai())),
                other => return Err(format!("unknown --backend '{other}' (own or openai)\n{USAGE}").into()),
            };

            let mut translator = tl_rag::translate::Translator::load_default();
            if let Some(t) = translator.as_mut().filter(|_| gpu) {
                t.model.to_gpu()?;
            }

            // тексты игры английские. Внешняя LLM переводит русский вопрос сама; для своей
            // модели русские имена заменяются английскими (так она и обучалась), а к вопросу
            // для поиска дописываются английские слова из словаря
            let (query_text, prompt_question) = if backend == "own" {
                let normalized = index.names(&collection)?.normalize(&text);
                if normalized != text {
                    eprintln!("question: {normalized}");
                }
                let searched = match &translator {
                    Some(t) => t.translate_many(&[&normalized]).pop().unwrap_or_else(|| normalized.clone()),
                    None => normalized.clone(),
                };
                let prompt_q = match tl_rag::translate::lang_of(&normalized) {
                    Some(lang) if translator.is_some() && searched != normalized => {
                        tl_rag::qa::lang_mark(lang, &searched)
                    }
                    _ => normalized,
                };
                (searched, prompt_q)
            } else {
                (text.clone(), text.clone())
            };
            let query = match (&*backend, needs_translation(&text), dry_run) {
                ("openai", true, false) => translate_query(&openai(), &text)?,
                _ => expand_query(&query_text),
            };
            if query != text && query != query_text {
                eprintln!("search query: {query}");
            }

            let hits = index.search(&collection, &query, k)?;
            if hits.is_empty() {
                println!("Nothing relevant found in '{collection}'.");
                return Ok(());
            }
            let (prompt, used) = answerer.prompt(&prompt_question, &query, &hits);

            if !dry_run && answerer.refuses(&query, &used) {
                println!("{}\n", if needs_translation(&text) { qa::NO_ANSWER_RU } else { qa::NO_ANSWER_EN });
                return Ok(());
            }

            if dry_run || show_prompt {
                println!("=== prompt for {} ===\n{prompt}\n=== end of prompt ===\n", answerer.name());
            }
            if !dry_run {
                eprintln!("asking {}...", answerer.name());
                let t0 = Instant::now();
                let answer = answerer.complete(&prompt)?;
                println!("{answer}\n");
                eprintln!("({:.1}s)", t0.elapsed().as_secs_f32());
            }
            if let Some(facts) = tl_rag::CANONICAL_GRAPH.synthesize_relation_paths(&text) {
                let trimmed = facts.trim_start_matches("[Связи графа: ").trim_end_matches(']');
                println!("Knowledge Graph (GraphRAG):");
                for path in trimmed.split("; ") {
                    println!("  🔗 {path}");
                }
                println!();
            }
            println!("Sources:");
            for (i, h) in used.iter().enumerate() {
                println!("  [{}] {}{}", i + 1, h.title, if h.canon { "" } else { " (fan)" });
            }
        }
        "eval" => {
            let path = if text.is_empty() { "data/eval/lore.jsonl" } else { text.as_str() };
            let questions = lore_eval::load(path)?;
            let mut answerer = OwnModel::load(&model_path, &tokenizer_path)?;
            answerer.gate = tl_rag::gate::AnswerGate::load_default(index.operator_names(&collection)?);
            let device = if gpu { answerer.to_gpu()? } else { "CPU".to_string() };
            let mut translator = tl_rag::translate::Translator::load_default();
            if let Some(t) = translator.as_mut().filter(|_| gpu) {
                t.model.to_gpu()?;
            }
            let names = index.names(&collection)?;
            let rr = if index.has_reranker() { "BM25 + reranker" } else { "BM25" };
            let gate = answerer.gate.as_ref().map_or("none".to_string(), |g| format!("threshold {}", g.threshold));
            println!("{} questions from {path}, model {model_path} ({device}), search: {rr}, answer gate: {gate}, translator: {}\n", questions.len(), if translator.is_some() { "yes" } else { "no" });
            let t0 = Instant::now();
            let outcomes = lore_eval::run_all(&questions, &mut index, &collection, &names, &answerer, translator.as_ref(), k)?;
            let mut results = Vec::new();
            for (q, o) in questions.iter().zip(outcomes) {
                let mark = |b: bool| if b { "+" } else { "-" };
                let rank = o.rank.map_or("-".to_string(), |r| r.to_string());
                let answer: String = o.answer.chars().take(90).collect();
                if q.no_answer {
                    println!("{} {:<26} answer {}  {answer}", mark(o.correct), q.id, mark(o.correct));
                } else {
                    println!(
                        "{} {:<26} search {rank:>2} | prompt {} | answer {} | cite {}  {answer}",
                        mark(o.correct),
                        q.id,
                        o.in_prompt.map_or("-".to_string(), |n| format!("[{n}]")),
                        mark(o.correct),
                        mark(o.cited)
                    );
                }
                if verbose {
                    println!("    Q: {}\n    normalized: {}\n    query: {}\n    answer: {}", q.q, o.normalized, o.query, o.answer);
                } else if tl_rag::is_cyrillic_text(&q.q) && o.query != tl_rag::expand_query(&o.normalized) {
                    println!("    -> {}", o.query);
                }
                results.push((q, o));
            }
            println!("\n{:<12} {:>5} {:>8} {:>8} {:>8} {:>8}", "kind", "n", "search", "prompt", "answer", "cite");
            let table = lore_eval::tally(&results);
            // сначала виды вопросов, потом срезы
            let rows = table.iter().filter(|(k, _)| !k.starts_with("by:")).chain(table.iter().filter(|(k, _)| k.starts_with("by:")));
            for (kind, t) in rows {
                let t = *t;
                let pct = |x: usize, n: usize| if n == 0 { String::new() } else { format!("{:.0}%", 100.0 * x as f32 / n as f32) };
                // у вопросов без ответа нет нужного документа: поиск и ссылки считаются без них
                let (f, p, c) = (pct(t.found, t.with_doc), pct(t.in_prompt, t.with_doc), pct(t.cited, t.with_doc));
                println!("{kind:<12} {:>5} {f:>8} {p:>8} {:>8} {c:>8}", t.total, pct(t.correct, t.total));
            }
            println!("\nsearch: needed document in top {k}; prompt: it is among the sources the model sees;");
            println!("answer: key words present (or \"no answer\" where there is none); cite: [n] points to it.");
            println!("({:.1}s)", t0.elapsed().as_secs_f32());
        }
        "dump-search" if !text.is_empty() && from_file.is_some() => {
            let from = std::fs::read_to_string(from_file.as_deref().unwrap())?;
            let queries: Vec<String> = from.lines().filter_map(|l| l.split('\t').next()).map(str::to_string).collect();
            let t0 = Instant::now();
            let found = tl_rag::index::search_many(&mut index, &collection, &queries, k, threads, rerank_path.as_deref())?;
            eprintln!("{} queries in {:.2}s", queries.len(), t0.elapsed().as_secs_f32());
            write_dump(&text, &found)?;
        }
        "dump-translate" if !text.is_empty() => {
            // русский вопрос генератора (имена уже заменены, как при ответе) -> тот же по-английски
            let docs = index.documents(&collection)?;
            let ru = index.names(&collection)?;
            let mut out = BufWriter::new(File::create(&text)?);
            let mut n = 0;
            qa::generate_mixed(&docs, &qa_cfg, &mut tl_tensor::Rng::new(1), &mut |d, _| {
                if d.lang == "ru" {
                    let q = ru.normalize(&d.question).replace(['\t', '\n'], " ");
                    let _ = writeln!(out, "{q}\t{}\t{}\t{}", d.query_en().replace(['\t', '\n'], " "), d.kind, d.entity);
                    n += 1;
                }
                Some(None)
            });
            out.flush()?;
            eprintln!("{n} pairs -> {text}");
        }
        "translate" | "translate-eval" if !text.is_empty() => {
            // переводчик отдельно: один вопрос или отложенные пары (prompt/answer) с проверкой
            let path = std::env::var("TL_TRANSLATOR").unwrap_or_else(|_| tl_rag::translate::DEFAULT_PATH.to_string());
            let t = tl_rag::translate::Translator::load(&path, &tl_rag::translate::Translator::tokenizer_path())?;
            if gpu {
                t.model.to_gpu()?;
            }
            if cmd == "translate" {
                let q = index.names(&collection)?.normalize(&text);
                println!("{q}\n-> {}", t.translate_many(&[q.as_str()]).remove(0));
                return Ok(());
            }
            let rows: Vec<(String, String, String)> = std::fs::read_to_string(&text)?
                .lines()
                .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
                .filter_map(|v| {
                    let p = v["prompt"].as_str()?;
                    // «<|user|>\nru: вопрос\n<|assistant|>» (или zh:)
                    let q = p.split("<|user|>\n").nth(1)?.split("\n<|assistant|>").next()?;
                    let q = q.split_once(": ").map_or(q, |(_, q)| q).to_string();
                    Some((q, v["answer"].as_str()?.to_string(), v["kind"].as_str()?.to_string()))
                })
                .collect();
            let t0 = Instant::now();
            let got = t.translate_many(&rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>());
            // точное совпадение и F1 по словам (без регистра и знаков)
            let words = |s: &str| -> Vec<String> {
                s.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
            };
            let mut by: std::collections::BTreeMap<String, (usize, usize, f64)> = Default::default();
            for ((q, want, kind), out) in rows.iter().zip(&got) {
                let (w, o) = (words(want), words(out));
                // общие слова с учётом повторов: каждое слово эталона засчитывается один раз
                let mut left = w.clone();
                let common = o.iter().filter(|x| left.iter().position(|y| y == *x).map(|i| left.swap_remove(i)).is_some()).count() as f64;
                let f1 = if common == 0.0 { 0.0 } else { 2.0 * common / (w.len() + o.len()) as f64 };
                for k in [kind.as_str(), "ALL"] {
                    let e = by.entry(k.to_string()).or_default();
                    e.0 += 1;
                    e.1 += (w == o) as usize;
                    e.2 += f1;
                }
                if verbose {
                    println!("{q}\n  want: {want}\n  got:  {out}");
                }
            }
            println!("{:<22} {:>5} {:>7} {:>7}", "kind", "n", "exact", "F1");
            for (k, (n, ex, f1)) in &by {
                println!("{k:<22} {n:>5} {:>6.1}% {:>6.1}%", 100.0 * *ex as f64 / *n as f64, 100.0 * f1 / *n as f64);
            }
            eprintln!("({:.1}s)", t0.elapsed().as_secs_f32());
        }
        "dump-search" if !text.is_empty() => {
            let docs = index.documents(&collection)?;
            let names = index.names(&collection)?;
            let mut questions: Vec<String> = lore_eval::load("data/eval/lore-v2.jsonl")?.into_iter().map(|q| q.q).collect();
            let mut i = 0;
            qa::generate_mixed(&docs, &qa_cfg, &mut tl_tensor::Rng::new(1), &mut |d, _| {
                i += 1;
                if i % 4 == 0 {
                    questions.push(d.question.clone());
                }
                Some(None)
            });
            let queries: Vec<String> = questions.iter().map(|q| expand_query(&names.normalize(q))).collect();
            let t0 = Instant::now();
            let found = tl_rag::index::search_many(&mut index, &collection, &queries, k, threads, rerank_path.as_deref())?;
            eprintln!("{} queries in {:.1}s", queries.len(), t0.elapsed().as_secs_f32());
            write_dump(&text, &found)?;
        }
        "leaks" => {
            let rows = tl_rag::leaks::load(&text)?;
            println!("{} examples. Guessing by majority for each feature value, vs without it:\n", rows.len());
            let mut last = "";
            for l in tl_rag::leaks::measure(&rows) {
                if l.target != last {
                    println!("{:<34} {:>8} {:>8}   ({})", "feature", "guessed", "without", l.target);
                    last = l.target;
                }
                // признак, который угадывает заметно лучше, чем ничего, — подсказка
                let expected = l.feature.ends_with("(expected)");
                let flag = if !expected && l.accuracy - l.baseline > 0.2 { "  <-- shortcut" } else { "" };
                println!("{:<34} {:>7.0}% {:>7.0}%{flag}", l.feature, 100.0 * l.accuracy, 100.0 * l.baseline);
                if l.feature.ends_with("(expected)") {
                    println!();
                }
            }
            println!("question kind by source types:");
            for (types, kinds) in tl_rag::leaks::crosstab(&rows, "any scene", "question kind") {
                println!("  any scene = {types:<5} {kinds:?}");
            }
            // все признаки обстановки сразу — бустингом (учится на половине, проверка на другой)
            println!("\nall prompt features at once (gradient boosting, without the question):");
            println!("{:<36} {:>8} {:>8}   most used features", "target", "guessed", "without");
            for l in tl_rag::leaks::measure_boosted(&text)? {
                let flag = if l.accuracy - l.baseline > 0.15 { "  <-- shortcut" } else { "" };
                let top: Vec<String> = l.top.iter().map(|(n, g)| format!("{n} {:.0}%", 100.0 * g)).collect();
                println!("{:<36} {:>7.0}% {:>7.0}%   {}{flag}", l.target, 100.0 * l.accuracy, 100.0 * l.baseline, top.join(", "));
            }
        }
        "train-gate" => {
            use tl_rag::gate::{feature_names, gate_features};
            let out = if text.is_empty() { tl_rag::gate::DEFAULT_PATH } else { text.as_str() };
            let docs = index.documents(&collection)?;
            let ru = index.names(&collection)?;
            let operator_names = index.operator_names(&collection)?;
            let tok = tl_tokenizer::Tokenizer::load(&tokenizer_path)?;
            // вопросы генератора с настоящим поиском — как при ответе; у трети ещё и вариант
            // без кусков с ответом (отказ с правдоподобными источниками)
            let mut items: Vec<(String, String, String, String)> = Vec::new(); // (вопрос, запрос, ответ, сущность)
            qa::generate_mixed(&docs, &qa_cfg, &mut tl_tensor::Rng::new(1), &mut |d, _| {
                let normalized = ru.normalize(&d.question);
                let query = expand_query(&normalized);
                items.push((normalized, query, d.must_contain.clone(), d.entity.clone()));
                Some(None)
            });
            let queries: Vec<String> = items.iter().map(|i| i.1.clone()).collect();
            let found = tl_rag::index::search_many(&mut index, &collection, &queries, k, threads, rerank_path.as_deref())?;
            let names = feature_names();
            let d = names.len();
            let empty = || tl_boost::Dataset { x: Vec::new(), d, y: Vec::new(), groups: Vec::new() };
            let (mut train, mut test) = (empty(), empty());
            for (i, (normalized, query, must, entity)) in items.iter().enumerate() {
                let Some(hits) = found.get(query) else { continue };
                for remove in [false, true] {
                    if remove && !qa::stable_hash(&format!("gate-neg {i}")).is_multiple_of(3) {
                        continue;
                    }
                    let hits: Vec<tl_rag::Hit> =
                        hits.iter().filter(|h| !remove || !h.text.contains(must.as_str())).cloned().collect();
                    if hits.is_empty() {
                        continue;
                    }
                    let (sources, used) = select_sources(&tok, ctx, qa_cfg.n_sources, qa_cfg.source_words, normalized, query, &hits);
                    let part = if qa::is_eval(entity, 20) { &mut test } else { &mut train };
                    part.x.extend(gate_features(query, &operator_names, &used));
                    part.y.push(sources.iter().any(|s| s.contains(must.as_str())) as u8 as f32);
                }
            }
            let pos = |p: &tl_boost::Dataset| p.y.iter().filter(|&&y| y > 0.5).count();
            println!(
                "{} train ({} with the answer), {} held out ({} with the answer)",
                train.n(),
                pos(&train),
                test.n(),
                pos(&test)
            );
            // подобраны на каждой десятой группе обучающих данных (tl-boost example bench_csv tune):
            // отложенная точность 96.33 -> 96.53%, logloss 0.0925 -> 0.0896
            let params = tl_boost::Params { trees: 600, depth: 7, learning_rate: 0.05, bins: 255, ..Default::default() };
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let t0 = Instant::now();
            let model = tl_boost::train(&train, tl_boost::Objective::Logistic, &params, &refs);
            println!("trained {} trees in {:.1}s\n", model.n_trees(), t0.elapsed().as_secs_f32());
            if let Some(dir) = &dump_dir {
                dump_dataset(dir, "gate-train", &train, None)?;
                dump_dataset(dir, "gate-test", &test, Some(&model))?;
            }
            println!("held out (unseen entities): threshold | accuracy | answers kept (of with answer) | refusals right (of without)");
            let probs: Vec<f32> = (0..test.n()).map(|i| model.probability(test.row(i))).collect();
            for th in [0.2f32, 0.3, 0.4, 0.5, 0.6, 0.7] {
                let (mut ok, mut kept, mut refused) = (0, 0, 0);
                for (p, y) in probs.iter().zip(&test.y) {
                    let says = *p >= th;
                    ok += (says == (*y > 0.5)) as usize;
                    kept += (says && *y > 0.5) as usize;
                    refused += (!says && *y < 0.5) as usize;
                }
                let (np, nn) = (pos(&test), test.n() - pos(&test));
                println!(
                    "  {th:.1} | {:.1}% | {:.1}% | {:.1}%",
                    100.0 * ok as f32 / test.n() as f32,
                    100.0 * kept as f32 / np.max(1) as f32,
                    100.0 * refused as f32 / nn.max(1) as f32
                );
            }
            println!("\nfeature importance (top 10):");
            for (name, share) in model.importance().into_iter().take(10) {
                println!("  {name:<40} {:>5.1}%", 100.0 * share);
            }
            std::fs::write(out, model.save())?;
            println!("\nsaved {out}");
        }
        "train-rerank" => {
            use tl_rag::rerank::{features, FEATURES};
            let out = if text.is_empty() { tl_rag::rerank::DEFAULT_PATH } else { text.as_str() };
            let docs = index.documents(&collection)?;
            let ru = index.names(&collection)?;
            let operator_names = index.operator_names(&collection)?.to_vec();
            // вопросы генератора обучающих пар: известно, что должно быть в нужном фрагменте
            let mut items: Vec<(String, String, String, String)> = Vec::new(); // (запрос, ответ, сущность, вид)
            qa::generate_mixed(&docs, &qa_cfg, &mut tl_tensor::Rng::new(1), &mut |d, _| {
                let query = expand_query(&ru.normalize(&d.question));
                let kind = d.kind.split(':').next().unwrap_or("").to_string();
                items.push((query, d.must_contain.clone(), d.entity.clone(), kind));
                Some(None)
            });
            let queries: Vec<String> = items.iter().map(|i| i.0.clone()).collect();
            let found =
                tl_rag::index::search_many(&mut index, &collection, &queries, tl_rag::index::RERANK_CANDIDATES, threads, None)?;

            // группа — кандидаты на один вопрос; без нужного среди кандидатов учиться нечему
            struct Part {
                data: tl_boost::Dataset,
                kinds: Vec<String>,
            }
            let empty = || Part { data: tl_boost::Dataset { x: Vec::new(), d: FEATURES.len(), y: Vec::new(), groups: Vec::new() }, kinds: Vec::new() };
            let (mut train, mut test) = (empty(), empty());
            let mut seen = std::collections::HashSet::new();
            for (query, must, entity, kind) in &items {
                if !seen.insert((query, must)) {
                    continue;
                }
                let Some(hits) = found.get(query).filter(|h| !h.is_empty()) else { continue };
                // нужность: 2 — в куске есть ответ, 1 — другой кусок того же документа (контекст о том же),
                // 0 — остальное. Без степени 1 ранжировщик ставил под нужный кусок посторонние сцены
                let answer_docs: Vec<&str> =
                    hits.iter().filter(|h| h.text.contains(must.as_str())).map(|h| h.title.as_str()).collect();
                if answer_docs.is_empty() {
                    continue;
                }
                let labels: Vec<f32> = hits
                    .iter()
                    .map(|h| if h.text.contains(must.as_str()) { 2.0 } else if answer_docs.contains(&h.title.as_str()) { 1.0 } else { 0.0 })
                    .collect();
                let part = if qa::is_eval(entity, 20) { &mut test } else { &mut train };
                let names = tl_rag::index::find_names(query, &operator_names);
                let best = hits.iter().map(|h| h.score).fold(0.0, f32::max);
                for (r, h) in hits.iter().enumerate() {
                    part.data.x.extend(features(query, &names, h, r, best));
                }
                part.data.y.extend(labels);
                part.data.groups.push(hits.len());
                part.kinds.push(kind.clone());
            }
            println!(
                "{} questions with the answer among {} BM25 candidates: {} train, {} held out (unseen entities)",
                train.kinds.len() + test.kinds.len(),
                tl_rag::index::RERANK_CANDIDATES,
                train.kinds.len(),
                test.kinds.len()
            );
            // подобраны так же: нужный кусок первым на отложенных 96.9 -> 97.2%
            let params = tl_boost::Params { trees: 300, depth: 7, learning_rate: 0.1, bins: 255, ..Default::default() };
            let t0 = Instant::now();
            let model = tl_boost::train(&train.data, tl_boost::Objective::LambdaRank, &params, FEATURES);
            println!("trained {} trees in {:.1}s\n", model.n_trees(), t0.elapsed().as_secs_f32());
            if let Some(dir) = &dump_dir {
                dump_dataset(dir, "rerank-train", &train.data, None)?;
                dump_dataset(dir, "rerank-test", &test.data, Some(&model))?;
            }

            // доля вопросов, где нужный фрагмент в первых n: по BM25 и после переранжирования
            let d = &test.data;
            let model_scores: Vec<f32> = (0..d.n()).map(|i| model.predict(d.row(i))).collect();
            let bm25_scores: Vec<f32> = (0..d.n()).map(|i| -d.row(i)[2]).collect(); // по месту в выдаче
            let hit_at = |scores: &[f32], n: usize, kind: Option<&str>| {
                let (mut hit, mut total, mut start) = (0, 0, 0);
                for (gi, &len) in d.groups.iter().enumerate() {
                    if kind.is_none_or(|k| k == test.kinds[gi]) {
                        let mut order: Vec<usize> = (start..start + len).collect();
                        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                        hit += order.iter().take(n).any(|&i| d.y[i] >= 2.0) as usize;
                        total += 1;
                    }
                    start += len;
                }
                (hit, total)
            };
            println!("answer in the first n candidates (held-out entities):");
            println!("{:<10} {:>6} {:>14} {:>14} {:>14} {:>14}", "kind", "n", "top-1 BM25", "top-1 rerank", "top-3 BM25", "top-3 rerank");
            let mut kinds: Vec<&str> = test.kinds.iter().map(String::as_str).collect();
            kinds.sort();
            kinds.dedup();
            for kind in std::iter::once(None).chain(kinds.into_iter().map(Some)) {
                let pct = |(h, t): (usize, usize)| format!("{:.1}%", 100.0 * h as f32 / t.max(1) as f32);
                let n = hit_at(&bm25_scores, 1, kind).1;
                println!(
                    "{:<10} {:>6} {:>14} {:>14} {:>14} {:>14}",
                    kind.unwrap_or("ALL"),
                    n,
                    pct(hit_at(&bm25_scores, 1, kind)),
                    pct(hit_at(&model_scores, 1, kind)),
                    pct(hit_at(&bm25_scores, 3, kind)),
                    pct(hit_at(&model_scores, 3, kind))
                );
            }
            // доля мест 2–3, занятых кусками того же документа, что и ответ (контекст о том же)
            let same_doc = |scores: &[f32]| {
                let (mut same, mut slots, mut start) = (0, 0, 0);
                for &len in &d.groups {
                    let mut order: Vec<usize> = (start..start + len).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                    for &i in order.iter().skip(1).take(2) {
                        same += (d.y[i] >= 1.0) as usize;
                        slots += 1;
                    }
                    start += len;
                }
                100.0 * same as f32 / slots.max(1) as f32
            };
            println!("places 2–3 taken by the answer's document: BM25 {:.0}%, rerank {:.0}%", same_doc(&bm25_scores), same_doc(&model_scores));
            println!("\nfeature importance (share of split gain):");
            for (name, share) in model.importance() {
                println!("  {name:<28} {:>5.1}% {}", 100.0 * share, "█".repeat((share * 50.0).round() as usize));
            }
            std::fs::write(out, model.save())?;
            println!("\nsaved {out}");
        }
        "make-qa" => {
            let out_dir = std::path::PathBuf::from(if text.is_empty() { "data/sft" } else { text.as_str() });
            let docs = index.documents(&collection)?;
            let mut rng = tl_tensor::Rng::new(1);
            let examples = if retrieved > 0.0 {
                // как при ответе: имена → поиск → источники, сжатые под контекст модели.
                // Решения по черновику (брать ли из поиска, перемешивать ли) зависят только от него
                // самого: тогда первый проход собирает запросы, а второй строит те же примеры
                let names = index.names(&collection)?;
                let tok = tl_tokenizer::Tokenizer::load(&tokenizer_path)?;
                let plan = |d: &qa::Draft| {
                    let mut own = tl_tensor::Rng::new(qa::stable_hash(&format!("{}|{}|{}", d.kind, d.lang, d.question)));
                    if own.next_f32() >= retrieved {
                        return None;
                    }
                    let normalized = names.normalize(&d.question);
                    let query = expand_query(&normalized);
                    Some((normalized, query, own))
                };
                let mut queries = Vec::new();
                qa::generate_mixed(&docs, &qa_cfg, &mut tl_tensor::Rng::new(1), &mut |d, _| {
                    plan(d).map(|(_, q, _)| {
                        queries.push(q);
                        None
                    })
                });
                eprintln!("{} drafts from the real search, {threads} threads", queries.len());
                let found = tl_rag::index::search_many(&mut index, &collection, &queries, k, threads, rerank_path.as_deref())?;
                qa::generate_mixed(&docs, &qa_cfg, &mut rng, &mut |d, _| {
                    let (normalized, query, mut own) = plan(d)?;
                    let hits = found.get(&query).filter(|h| !h.is_empty());
                    // отказ: из выдачи убираются куски с ответом, источники — из остальных
                    // (правдоподобные, но без ответа). Один бросок на черновик — всегда, чтобы
                    // остальные решения не зависели от --negatives
                    let refuse = own.next_f32() < negatives;
                    Some(hits.map(|hits| {
                        let kept: Vec<tl_rag::Hit>;
                        let hits: &[tl_rag::Hit] = if refuse {
                            kept = hits.iter().filter(|h| !h.text.contains(&d.must_contain)).cloned().collect();
                            &kept
                        } else {
                            hits
                        };
                        let (sources, _) =
                            select_sources(&tok, ctx, qa_cfg.n_sources, qa_cfg.source_words, &normalized, &query, hits);
                        let shuffle = own.next_f32() < 0.5;
                        qa::assemble_retrieved(d, &normalized, sources, shuffle, &mut own)
                    }))
                })
            } else {
                qa::generate(&docs, &qa_cfg, &mut rng)
            };
            std::fs::create_dir_all(&out_dir)?;
            let mut train = BufWriter::new(File::create(out_dir.join("train.jsonl"))?);
            let mut eval = BufWriter::new(File::create(out_dir.join("eval.jsonl"))?);
            let mut counts: BTreeMap<(String, &str, bool), usize> = BTreeMap::new();
            for e in &examples {
                let is_eval = qa::is_eval(&e.entity, 20);
                let line = serde_json::json!({
                    "kind": e.kind, "lang": e.lang, "entity": e.entity, "gold": e.gold,
                    "prompt": e.prompt(), "answer": e.answer,
                });
                writeln!(if is_eval { &mut eval } else { &mut train }, "{line}")?;
                let kind = e.kind.split(':').next().unwrap_or("").to_string();
                *counts.entry((kind, e.lang, is_eval)).or_default() += 1;
            }
            train.flush()?;
            eval.flush()?;

            println!("{:<10} {:<4} {:>7} {:>6}", "kind", "lang", "train", "eval");
            let keys: std::collections::BTreeSet<(String, &str)> = counts.keys().map(|(k, l, _)| (k.clone(), *l)).collect();
            for (k, l) in keys {
                let get = |ev: bool| counts.get(&(k.clone(), l, ev)).copied().unwrap_or(0);
                println!("{k:<10} {l:<4} {:>7} {:>6}", get(false), get(true));
            }
            let mut gold_at: BTreeMap<usize, usize> = BTreeMap::new();
            for e in &examples {
                *gold_at.entry(e.gold).or_default() += 1;
            }
            println!("needed source at position (0 = none): {gold_at:?}");
            let negatives = examples.iter().filter(|e| e.gold == 0).count();
            println!("total {} examples, {negatives} without an answer in the sources -> {}", examples.len(), out_dir.display());
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

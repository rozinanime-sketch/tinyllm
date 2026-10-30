//! CLI для сбора данных.
//!
//!   tl-data ingest arknights <каталог .../en_US/gamedata>
//!   tl-data aliases [коллекция]
//!   tl-data stats
//!   tl-data search <коллекция> <запрос...>
//!   tl-data export <коллекция> <файл>
//!
//! Хранилище — каталог из переменной TL_STORE (по умолчанию data/store).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use tl_data::{arknights, wiki, Document, Result, Source, Store};

const DEFAULT_STORE: &str = "data/store";

const USAGE: &str = "usage:
  tl-data ingest arknights <path/to/en_US/gamedata>
  tl-data ingest-jsonl <path/to/documents.jsonl>
  tl-data aliases [collection]       Russian names from arknights.wiki.gg/ru, checked against our data
  tl-data aliases-cn <gamedata root with cn/ and en/>   Chinese names by game ids (operators, factions, enemies, skills, modules)
  tl-data wiki-characters [preview.txt]   NPC biographies from the English arknights.wiki.gg (trust 3)
  tl-data wiki-lore [preview.txt]         Factions and locations lore from arknights.wiki.gg (trust 3)
  tl-data stats
  tl-data search <collection> <query...>
  tl-data export <collection> <out.txt> [lang]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            // у сетевых ошибок настоящая причина лежит во вложенной ошибке
            let mut cause = e.source();
            while let Some(c) = cause {
                eprintln!("  caused by: {c}");
                cause = c.source();
            }
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<()> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let dir = std::env::var("TL_STORE").unwrap_or_else(|_| DEFAULT_STORE.to_string());
    let store = || Store::open(&dir);

    match args.as_slice() {
        ["ingest", "arknights", path] => {
            let src = arknights::GameData::new(*path, "en");
            let docs = src.documents()?;
            let n = store()?.upsert(&docs)?;
            println!("{}: saved {n} documents", src.name());
        }
        ["ingest", "arknights", path, lang] => {
            let src = arknights::GameData::new(*path, lang);
            let docs = src.documents()?;
            let n = store()?.upsert(&docs)?;
            println!("{}: saved {n} documents", src.name());
        }
        ["ingest-jsonl", path] => {
            let file = File::open(path)?;
            let reader = std::io::BufReader::new(file);
            let mut docs = Vec::new();
            use std::io::BufRead;
            for line in reader.lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(&line)?;
                docs.push(Document {
                    collection: v["collection"].as_str().unwrap_or("arknights").to_string(),
                    source: v["source"].as_str().unwrap_or("custom").to_string(),
                    external_id: v["external_id"].as_str().ok_or("missing external_id")?.to_string(),
                    title: v["title"].as_str().unwrap_or("").to_string(),
                    url: v["url"].as_str().map(str::to_string),
                    canon: v["canon"].as_bool().unwrap_or(true),
                    lang: v["lang"].as_str().unwrap_or("en").to_string(),
                    metadata: v["metadata"].clone(),
                    body: v["body"].as_str().ok_or("missing body")?.to_string(),
                });
            }
            let n = store()?.upsert(&docs)?;
            println!("ingest-jsonl: saved {n} documents from {path}");
        }
        ["aliases", rest @ ..] if rest.len() <= 1 => {
            let collection = rest.first().copied().unwrap_or("arknights");
            let mut st = store()?;
            println!("fetching names from {} ...", wiki::RU_WIKI_API);
            let mut names = wiki::fetch_names(|kind, pages| println!("  {kind}: {pages} pages"))?;
            // таблица имён шаблона {{C|…}}: там и операторы без своей статьи; вид — по нашим
            // данным (есть досье — оператор)
            let table = wiki::fetch_name_table()?;
            println!("  {}: {} names", wiki::NAME_TABLE, table.len());
            for (en, ru) in table {
                if names.iter().any(|n| n.en == en && n.ru == ru) {
                    continue;
                }
                let kind = if st.has_operator(collection, &en) { "operator" } else { "character" };
                names.push(wiki::WikiName { kind: kind.into(), page: wiki::NAME_TABLE.into(), ru, en, game_id: None });
            }
            let mut checked = Vec::with_capacity(names.len());
            for n in names {
                let ok = st.verify_name(collection, &n)?;
                checked.push((n, ok));
            }
            let saved = st.replace_aliases(collection, "ru-wiki", &checked)?;

            println!("{:<10} {:>6} {:>9}", "kind", "names", "verified");
            for (_, kind) in wiki::INFOBOXES {
                let of_kind: Vec<_> = checked.iter().filter(|(n, _)| n.kind == *kind).collect();
                let ok = of_kind.iter().filter(|(_, v)| *v).count();
                println!("{kind:<10} {:>6} {:>9}", of_kind.len(), ok);
            }
            let sample: Vec<String> = checked.iter().filter(|(_, v)| *v).take(8).map(|(n, _)| format!("{} → {}", n.ru, n.en)).collect();
            println!("verified, e.g.: {}", sample.join(", "));
            let bad: Vec<String> = checked.iter().filter(|(_, v)| !*v).take(8).map(|(n, _)| format!("{} → {}", n.ru, n.en)).collect();
            println!("not found in our data (kept, but not used), e.g.: {}", bad.join(", "));
            println!("saved {saved} aliases");
        }
        ["aliases-cn", root] => {
            // китайские названия по игровым id (выгрузки root/cn и root/en): из самой игры —
            // проверять нечего
            let names = arknights::names_cn::names(std::path::Path::new(root))?;
            let checked: Vec<(wiki::WikiName, bool)> = names.into_iter().map(|n| (n, true)).collect();
            let saved = store()?.replace_aliases("arknights", "gamedata-cn", &checked)?;
            let mut by: std::collections::BTreeMap<&str, usize> = Default::default();
            for (n, _) in &checked {
                *by.entry(n.kind.as_str()).or_default() += 1;
            }
            println!("{by:?}");
            let sample: Vec<String> = checked.iter().step_by(400).take(8).map(|(n, _)| format!("{} → {}", n.ru, n.en)).collect();
            println!("e.g.: {}", sample.join(", "));
            println!("saved {saved} chinese names");
        }
        ["wiki-characters", rest @ ..] if rest.len() <= 1 => {
            // биографии NPC с английской вики (уровень доверия 3); весь текст — ещё и в файл,
            // чтобы посмотреть глазами
            let preview = rest.first().copied().unwrap_or("data/wiki-characters.txt");
            println!("fetching characters from {} ...", wiki::EN_WIKI_API);
            let docs = tl_data::characters::fetch(|n| println!("  {n} pages with a character infobox"))?;
            let mut w = BufWriter::new(File::create(preview)?);
            for d in &docs {
                writeln!(w, "{}
{}
", d.body, "-".repeat(60))?;
            }
            w.flush()?;
            let n = store()?.upsert(&docs)?;
            let chars: usize = docs.iter().map(|d| d.body.chars().count()).sum();
            println!("saved {n} character documents ({chars} characters), text in {preview}");
        }
        ["wiki-lore", rest @ ..] if rest.len() <= 1 => {
            let preview = rest.first().copied().unwrap_or("data/wiki-lore.txt");
            println!("fetching world lore from {} ...", wiki::EN_WIKI_API);
            let docs = tl_data::characters::fetch_world_lore(|kind, n| println!("  {kind}: {n} pages"))?;
            let mut w = BufWriter::new(File::create(preview)?);
            for d in &docs {
                writeln!(w, "{}\n{}\n", d.body, "-".repeat(60))?;
            }
            w.flush()?;
            let n = store()?.upsert(&docs)?;
            let chars: usize = docs.iter().map(|d| d.body.chars().count()).sum();
            println!("saved {n} world lore documents ({chars} characters), text in {preview}");
        }
        ["stats"] => {
            println!("{:<12} {:<10} {:>9} {:>14}", "collection", "source", "documents", "characters");
            for s in store()?.stats() {
                println!("{:<12} {:<10} {:>9} {:>14}", s.collection, s.source, s.documents, s.chars);
            }
        }
        ["search", collection, query @ ..] if !query.is_empty() => {
            for (title, snippet) in store()?.search(collection, &query.join(" "), 5) {
                println!("## {title}\n{snippet}\n");
            }
        }
        ["export", collection, out] => {
            let mut w = BufWriter::new(File::create(out)?);
            let n = store()?.export_corpus(collection, &mut w)?;
            println!("wrote {n} documents to {out}");
        }
        ["export", collection, out, lang] => {
            let mut w = BufWriter::new(File::create(out)?);
            let n = store()?.export_corpus_filtered(collection, Some(lang), &mut w)?;
            println!("wrote {n} ({lang}) documents to {out}");
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

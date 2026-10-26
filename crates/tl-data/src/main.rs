//! CLI для сбора данных.
//!
//!   tl-data migrate
//!   tl-data ingest arknights <каталог .../en_US/gamedata>
//!   tl-data aliases [коллекция]
//!   tl-data stats
//!   tl-data search <коллекция> <запрос...>
//!   tl-data export <коллекция> <файл>
//!
//! База берётся из переменной DATABASE_URL (по умолчанию — локальный контейнер из README).

use std::fs::File;
use std::io::BufWriter;
use std::process::ExitCode;

use tl_data::{arknights, wiki, Result, Source, Store};

const DEFAULT_DB: &str = "postgresql://tinyllm:tinyllm@localhost:5434/tinyllm";

const USAGE: &str = "usage:
  tl-data migrate
  tl-data ingest arknights <path/to/en_US/gamedata>
  tl-data aliases [collection]       Russian names from arknights.wiki.gg/ru, checked against our data
  tl-data stats
  tl-data search <collection> <query...>
  tl-data export <collection> <out.txt>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            // у postgres-ошибок настоящая причина лежит во вложенной ошибке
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
    let url = std::env::var("DATABASE_URL").unwrap_or_else(|_| DEFAULT_DB.to_string());
    let store = || -> Result<Store> {
        let mut st = Store::connect(&url)?;
        st.migrate()?;
        Ok(st)
    };

    match args.as_slice() {
        ["migrate"] => {
            store()?;
            println!("schema is up to date");
        }
        ["ingest", "arknights", path] => {
            let src = arknights::GameData::new(*path, "en");
            let docs = src.documents()?;
            let n = store()?.upsert(&docs)?;
            println!("{}: saved {n} documents", src.name());
        }
        ["aliases", rest @ ..] if rest.len() <= 1 => {
            let collection = rest.first().copied().unwrap_or("arknights");
            let mut st = store()?;
            println!("fetching names from {} ...", wiki::RU_WIKI_API);
            let names = wiki::fetch_names(|kind, pages| println!("  {kind}: {pages} pages"))?;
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
        ["stats"] => {
            println!("{:<12} {:<10} {:>9} {:>14}", "collection", "source", "documents", "characters");
            for s in store()?.stats()? {
                println!("{:<12} {:<10} {:>9} {:>14}", s.collection, s.source, s.documents, s.chars);
            }
        }
        ["search", collection, query @ ..] if !query.is_empty() => {
            for (title, snippet) in store()?.search(collection, &query.join(" "), 5)? {
                println!("## {title}\n{snippet}\n");
            }
        }
        ["export", collection, out] => {
            let mut w = BufWriter::new(File::create(out)?);
            let n = store()?.export_corpus(collection, &mut w)?;
            println!("wrote {n} documents to {out}");
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

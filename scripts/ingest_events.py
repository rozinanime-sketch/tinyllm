#!/usr/bin/env python3
"""Страницы событий с вики: пересказы сюжета каждого ивента.

Это тот слой, который фанаты цитируют в спорах о каноне: что произошло в
«Heart of Surging Flame», кто и зачем. В store его не было вообще — у tl-data есть
только персонажи, фракции и локации.

    python3 scripts/ingest_events.py            # EN (~170) + RU (~16)
    python3 scripts/ingest_events.py --dry-run
    tl-data ingest-jsonl data/store/imported_events.jsonl

Очистка разметки берётся из ingest_wiki_ru.py, чтобы не держать две копии.
"""
import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from ingest_wiki_ru import clean  # переиспользуем чистилку викитекста

OUT = Path("/home/alex/Проекты/tinyllm/data/store/imported_events.jsonl")
USER_AGENT = "tinyllm-data/0.1 (personal non-commercial project)"
PAUSE = 1.0

SOURCES = [
    # (api, шаблон, язык, источник в store, домен для ссылки)
    ("https://arknights.wiki.gg/api.php", "Template:Event infobox", "en", "wiki-event-en", "arknights.wiki.gg"),
    ("https://arknights.wiki.gg/ru/api.php", "Шаблон:Инфобокс событие", "ru", "wiki-event-ru", "arknights.wiki.gg/ru"),
]

CYR = re.compile(r"[\u0400-\u04FF]")


def api(url, params):
    query = urllib.parse.urlencode({"format": "json", **params})
    request = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def pages_with_template(url, template):
    titles, cont = [], None
    while True:
        params = {"action": "query", "list": "embeddedin", "eititle": template,
                  "einamespace": 0, "eilimit": 500}
        if cont:
            params["eicontinue"] = cont
        data = api(url, params)
        titles += [row["title"] for row in data["query"]["embeddedin"]]
        cont = data.get("continue", {}).get("eicontinue")
        if not cont:
            return titles
        time.sleep(PAUSE)


def wikitexts(url, titles):
    out = {}
    for start in range(0, len(titles), 50):
        data = api(url, {"action": "query", "prop": "revisions", "rvprop": "content",
                         "rvslots": "main", "titles": "|".join(titles[start:start + 50])})
        for page in data["query"]["pages"].values():
            text = (page.get("revisions") or [{}])[0].get("slots", {}).get("main", {}).get("*")
            if text:
                out[page["title"]] = text
        time.sleep(PAUSE)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-chars", type=int, default=800)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    rows = []
    for url, template, lang, source, domain in SOURCES:
        titles = sorted(set(pages_with_template(url, template)))
        print(f"{source}: {len(titles)} страниц")
        raw = wikitexts(url, titles)
        for title in titles:
            body = clean(raw.get(title, ""))
            if len(body) < args.min_chars:
                continue
            letters = [c for c in body if c.isalpha()]
            # у русских страниц требуем кириллицу, у английских — не требуем
            if lang == "ru" and letters and len(CYR.findall(body)) / len(letters) < 0.4:
                continue
            rows.append({
                "collection": "arknights",
                "source": source,
                "external_id": f"event:{lang}:{title}",
                "title": title,
                "url": f"https://{domain}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                "canon": True,
                "lang": lang,
                "metadata": {"origin": domain, "kind": "event", "trust": 3},
                "body": body,
            })

    chars = sum(len(row["body"]) for row in rows)
    print(f"готово: {len(rows)} событий, {chars} символов")
    if rows:
        print(f"\n--- пример: {rows[0]['title']} ---\n{rows[0]['body'][:400]}")
    if args.dry_run:
        print("\n(dry-run: файл не пишется)")
        return

    with Path(args.out).open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"записано: {args.out}")
    print("дальше: tl-data ingest-jsonl", args.out)


if __name__ == "__main__":
    main()

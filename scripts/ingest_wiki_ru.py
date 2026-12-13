#!/usr/bin/env python3
"""Русский лор из русской вики Arknights (arknights.wiki.gg/ru) в store.

Зачем: в store 11 488 английских документов и 83 русских, поэтому модель не может знать
лор по-русски. Русская вики переведена людьми — это лучше и дешевле машинного перевода.

Что делает:
 1. Находит страницы по русским шаблонам инфобоксов (Инфобокс персонаж / группа / местность).
 2. Забирает викитекст через MediaWiki API.
 3. Чистит разметку: шаблоны, файлы, таблицы, ссылки — остаётся проза с заголовками.
 4. Пишет documents.jsonl (source="wiki-ru", lang="ru").

Дальше:
    tl-data ingest-jsonl data/store/imported_wiki_ru.jsonl
    python3 scripts/rebuild_pipeline.py

Только стандартная библиотека.
"""
import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://arknights.wiki.gg/ru/api.php"
OUT = Path("/home/alex/Проекты/tinyllm/data/store/imported_wiki_ru.jsonl")
USER_AGENT = "tinyllm-data/0.1 (personal non-commercial project)"
PAUSE = 1.0

# Шаблоны-инфобоксы русской вики: по ним видно, что страница — про лор, а не про механику.
TEMPLATES = [
    "Шаблон:Инфобокс персонаж",
    "Шаблон:Инфобокс группа",
    "Шаблон:Инфобокс местность",
    "Шаблон:Инфобокс компания",
    "Шаблон:Инфобокс событие",
]

CYR = re.compile(r"[\u0400-\u04FF]")


def api(params):
    query = urllib.parse.urlencode({"format": "json", **params})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def pages_with_template(title):
    titles, cont = [], None
    while True:
        params = {"action": "query", "list": "embeddedin", "eititle": title,
                  "einamespace": 0, "eilimit": 500}
        if cont:
            params["eicontinue"] = cont
        data = api(params)
        titles += [row["title"] for row in data["query"]["embeddedin"]]
        cont = data.get("continue", {}).get("eicontinue")
        if not cont:
            return titles
        time.sleep(PAUSE)


def wikitexts(titles):
    out = {}
    for start in range(0, len(titles), 50):
        batch = titles[start:start + 50]
        data = api({"action": "query", "prop": "revisions", "rvprop": "content",
                    "rvslots": "main", "titles": "|".join(batch)})
        for page in data["query"]["pages"].values():
            text = page.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*")
            if text:
                out[page["title"]] = text
        print(f"  забрано {min(start + 50, len(titles))}/{len(titles)}")
        time.sleep(PAUSE)
    return out


def strip_templates(text):
    """Убирает {{...}} с учётом вложенности."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
        elif text.startswith("}}", i) and depth:
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def strip_tables(text):
    """Убирает {| ... |} (вики-таблицы) с учётом вложенности."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("{|", i):
            depth += 1
            i += 2
        elif text.startswith("|}", i) and depth:
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def clean(text):
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<ref[^>]*/>", " ", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.S)
    text = strip_tables(text)
    text = strip_templates(text)
    text = re.sub(r"\[\[(?:Файл|File|Изображение):[^\]]*\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)   # [[ссылка|текст]] -> текст
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)              # [[ссылка]] -> ссылка
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)   # [url текст] -> текст
    text = re.sub(r"\[https?://\S+\]", " ", text)
    text = re.sub(r"<[^>]{1,60}>", " ", text)                    # html-теги
    text = re.sub(r"'{2,}", "", text)                            # жирный/курсив
    text = re.sub(r"^[=]{2,}\s*(.+?)\s*[=]{2,}$", r"\1", text, flags=re.M)  # заголовки
    text = re.sub(r"^[*#:;]+\s*", "", text, flags=re.M)          # списки
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-chars", type=int, default=600)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    titles = []
    for template in TEMPLATES:
        found = pages_with_template(template)
        print(f"{template}: {len(found)} страниц")
        titles += found
    titles = sorted(set(titles))
    if args.limit:
        titles = titles[: args.limit]
    print(f"всего уникальных страниц: {len(titles)}")

    raw = wikitexts(titles)
    kept, skipped = [], {"коротко": 0, "мало кириллицы": 0}
    for title in titles:
        body = clean(raw.get(title, ""))
        if len(body) < args.min_chars:
            skipped["коротко"] += 1
            continue
        letters = [c for c in body if c.isalpha()]
        if letters and len(CYR.findall(body)) / len(letters) < 0.5:
            skipped["мало кириллицы"] += 1
            continue
        kept.append((title, body))

    chars = sum(len(body) for _, body in kept)
    print(f"готово к записи: {len(kept)} документов, {chars} символов, пропущено {skipped}")
    if kept:
        print(f"\n--- пример: {kept[0][0]} ---\n{kept[0][1][:500]}")
    if args.dry_run:
        print("\n(dry-run: файл не пишется)")
        return

    with Path(args.out).open("w", encoding="utf-8") as out:
        for title, body in kept:
            out.write(json.dumps({
                "collection": "arknights",
                "source": "wiki-ru",
                "external_id": f"ru-wiki:{title}",
                "title": title,
                "url": f"https://arknights.wiki.gg/ru/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                "canon": True,
                "lang": "ru",
                "metadata": {"origin": "arknights.wiki.gg/ru", "trust": 3},
                "body": body,
            }, ensure_ascii=False) + "\n")
    print(f"записано: {args.out}")
    print("дальше: tl-data ingest-jsonl", args.out)


if __name__ == "__main__":
    main()

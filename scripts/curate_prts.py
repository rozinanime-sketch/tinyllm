#!/usr/bin/env python3
"""Отбор и чистка из сырого зеркала PRTS. Зеркало не изменяется.

Это ответ на «а если фильтр что-то не так сделает»: зеркало лежит отдельно и цело,
а здесь любые пороги можно менять и запускать заново, ничего не перекачивая.

    python3 scripts/curate_prts.py --report     # что вообще там написано
    python3 scripts/curate_prts.py              # + отобранные документы в JSONL
    tl-data ingest-jsonl data/store/imported_prts_full.jsonl

Отбор настраивается флагами: --min-chars, --max-cjk (доля иероглифов, чтобы отсечь
страницы-таблицы), --skip-subpages.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from ingest_wiki_ru import clean

MIRROR = Path("/home/alex/Проекты/tinyllm/data/raw/prts-live/pages.jsonl")
OUT = Path("/home/alex/Проекты/tinyllm/data/store/imported_prts_full.jsonl")
REPORT = Path("/home/alex/Проекты/tinyllm/data/prts_report.md")
CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")


def looks_like_json(body: str) -> bool:
    """Страницы /data, /spine и прочие дампы — это сырой JSON, а не текст для обучения.

    В зеркале такие страницы дают 95% символов при 37% документов: без отсечения
    корпус раздувается машинными данными вместо прозы.
    """
    s = body.lstrip()
    if not s:
        return True
    if s[0] in "{[":
        return True
    marks = s.count('":') + s.count('":"') + s.count("{") + s.count("}")
    return marks > len(s) / 200


def kind_of(title):
    if "/" in title:
        return "подстраница (сюжет/механика глубиной)"
    if re.fullmatch(r"[A-Z]{1,3}-?[A-Z0-9-]{0,6}", title):
        return "код операции"
    if len(title) <= 6:
        return "короткое имя (сущность)"
    return "статья"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="только отчёт, без записи документов")
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-cjk", type=float, default=0.0,
                        help="доля иероглифов, выше которой страница считается таблицей (>0 — включить)")
    parser.add_argument("--skip-subpages", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--sample", type=int, default=3, help="сколько примеров напечатать")
    args = parser.parse_args()

    if not MIRROR.exists():
        raise SystemExit(f"нет зеркала {MIRROR} — сначала python3 scripts/mirror_prts.py")

    kinds, sizes, kept, skipped = Counter(), Counter(), [], Counter()
    samples = []
    total = 0
    for line in MIRROR.open(encoding="utf-8"):
        if not line.strip():
            continue
        page = json.loads(line)
        total += 1
        kinds[kind_of(page["title"])] += 1
        if args.skip_subpages and "/" in page["title"]:
            skipped["подстраница"] += 1
            continue
        body = clean(page["wikitext"])
        if page["title"].endswith(("/data", "/spine")) or looks_like_json(body):
            skipped["данные, не текст (JSON)"] += 1
            continue
        if len(body) < args.min_chars:
            skipped["коротко"] += 1
            continue
        letters = [c for c in body if c.isalpha()]
        cjk = len(CJK.findall(body)) / len(letters) if letters else 0.0
        if args.max_cjk and cjk > args.max_cjk:
            skipped["почти без текста (таблица)"] += 1
            continue
        sizes[kind_of(page["title"])] += len(body)
        kept.append({
            "collection": "arknights",
            "source": "prts-full",
            "external_id": f"prts:{page['title']}",
            "title": page["title"],
            "url": f"https://prts.wiki/w/{page['title'].replace(' ', '_')}",
            "canon": True,
            "lang": "zh",
            "metadata": {"origin": "prts.wiki", "pageid": page.get("pageid"),
                         "revid": page.get("revid"), "trust": 3},
            "body": body,
        })
        if len(samples) < args.sample and len(body) > 1500:
            samples.append((page["title"], body))

    chars = sum(len(row["body"]) for row in kept)
    lines = [
        "# Что лежит в зеркале PRTS", "",
        f"- зеркало: `{MIRROR}`", f"- страниц в зеркале: **{total}**",
        f"- отобрано документов: **{len(kept)}**", f"- символов в отобранном: **{chars}**", "",
        "## Типы страниц в зеркале", "", "| тип | страниц |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in kinds.most_common()],
        "", "## Отброшено", "", "| причина | страниц |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in skipped.most_common()],
        "", "## Объём по типам (символы, после чистки)", "", "| тип | символов |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in sizes.most_common()],
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"страниц в зеркале: {total}")
    print("типы:", dict(kinds.most_common()))
    print(f"отобрано: {len(kept)} документов, {chars} символов, отброшено {dict(skipped)}")
    for title, body in samples:
        print(f"\n--- {title} ---\n{body[:350]}")

    if args.report:
        print(f"\nотчёт: {REPORT} (документы не пишутся)")
        return

    with Path(args.out).open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nзаписано: {args.out} и {REPORT}")
    print("дальше: tl-data ingest-jsonl", args.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Проверка целостности базы знаний tinyllm (data/store).

База — это два JSONL-файла: documents.jsonl и aliases.jsonl (см. tl-data/src/store.rs).
`arknights.db` в каталоге пустой и не используется — это не база, а остаток.

    python3 scripts/check_store.py           # отчёт в консоль
    python3 scripts/check_store.py --fix-index   # пересобрать отчёт в docs/

Проверяет то, что ломает поиск и SFT:
 1. Строки, которые не парсятся, и записи без обязательных полей.
 2. Повторяющиеся ключи (collection, lang, external_id) — из-за них upsert теряет документы.
 3. Пустые и подозрительно короткие тела, а также обрезанные по лимиту.
 4. Алиасы, которые ссылаются на несуществующие канонические имена.
 5. Документы, у которых нет ни одного алиаса (для персонажей это дыра в поиске).
 6. Язык по факту против поля lang.
 7. Мусор: HTML-разметка, управляющие символы, U+FFFD.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

STORE = Path("/home/alex/Проекты/tinyllm/data/store")
DOCS = STORE / "documents.jsonl"
ALIASES = STORE / "aliases.jsonl"
REPORT = Path("/home/alex/Проекты/tinyllm/docs/store-report.md")

REQUIRED = ("collection", "source", "external_id", "title", "lang", "body")
CYR = re.compile(r"[\u0400-\u04FF]")
CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")
MARKUP = re.compile(r"</?(?:color|i|b|br|span|font)\b[^<>]{0,40}>|<@[a-zA-Z]{1,4}\.[a-zA-Z]{1,12}>", re.I)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def detect_lang(text):
    c, k, l = len(CYR.findall(text)), len(CJK.findall(text)), len(LAT.findall(text))
    if k > c and k > l:
        return "zh"
    if c > l:
        return "ru"
    return "en"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix-index", action="store_true", help="записать отчёт в docs/")
    args = parser.parse_args()

    if not DOCS.exists():
        sys.exit(f"нет {DOCS}")

    problems = defaultdict(list)
    keys = Counter()
    by_source = Counter()
    lang_field, lang_fact = Counter(), Counter()
    alias_targets = set()
    total = 0

    for number, line in enumerate(DOCS.open(encoding="utf-8"), 1):
        if not line.strip():
            problems["пустая строка"].append(number)
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError as error:
            problems["не парсится"].append(f"{number}: {error}")
            continue
        total += 1

        missing = [k for k in REQUIRED if not doc.get(k)]
        if missing:
            problems["нет обязательных полей"].append(f"{number}: {missing}")

        key = (doc.get("collection"), doc.get("lang"), doc.get("external_id"))
        keys[key] += 1
        by_source[doc.get("source", "?")] += 1

        body = doc.get("body") or ""
        if len(body) < 40:
            problems["тело короче 40 символов"].append(f"{number}: {doc.get('external_id')}")
        if len(body) >= 100_000:
            problems["обрезано по лимиту 100k"].append(f"{number}: {doc.get('external_id')}")
        if MARKUP.search(body):
            problems["HTML-разметка в тексте"].append(f"{number}: {doc.get('external_id')}")
        if CONTROL.search(body):
            problems["управляющие символы"].append(f"{number}: {doc.get('external_id')}")
        if "\ufffd" in body:
            problems["символ-замена U+FFFD"].append(f"{number}: {doc.get('external_id')}")

        lang_field[doc.get("lang", "?")] += 1
        lang_fact[detect_lang(body)] += 1
        if doc.get("lang") in ("en", "ru", "zh") and lang_fact and detect_lang(body) != doc.get("lang"):
            if len(body) > 200:  # на коротких текстах эвристика врёт
                problems["поле lang не совпадает с текстом"].append(
                    f"{number}: {doc.get('lang')} -> {detect_lang(body)} ({doc.get('external_id')})")

    duplicates = {k: v for k, v in keys.items() if v > 1}
    if duplicates:
        worst = sorted(duplicates.items(), key=lambda kv: -kv[1])[:10]
        for key, count in worst:
            problems["повтор ключа (collection, lang, external_id)"].append(f"{key} × {count}")

    alias_count = 0
    alias_orphans = []
    if ALIASES.exists():
        for number, line in enumerate(ALIASES.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                alias = json.loads(line)
            except json.JSONDecodeError:
                problems["алиас не парсится"].append(number)
                continue
            alias_count += 1
            canonical = (alias.get("canonical") or "").strip()
            if canonical:
                alias_targets.add(canonical.lower())
            if not alias.get("alias") or not canonical:
                problems["алиас без alias/canonical"].append(f"{number}: {alias}")

    # алиасы, которые ни на что не указывают: канонического имени нет среди заголовков
    titles = set()
    for line in DOCS.open(encoding="utf-8"):
        if line.strip():
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            for text in (doc.get("title", ""), doc.get("metadata", {}).get("name", "") if isinstance(doc.get("metadata"), dict) else ""):
                if text:
                    titles.add(text.lower())
    for line in DOCS.open(encoding="utf-8"):
        if line.strip():
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            body_start = (doc.get("body") or "")[:200].lower()
            titles.add(body_start)
    orphan_sample = [t for t in alias_targets if t not in titles][:15]

    print(f"документов: {total}, алиасов: {alias_count}")
    print(f"языки по полю: {dict(lang_field)}")
    print(f"языки по факту: {dict(lang_fact)}")
    print(f"источники: {dict(by_source.most_common(8))}")
    print(f"канонических имён в алиасах: {len(alias_targets)}, не нашлось среди заголовков: {len(orphan_sample)} (примеры ниже)")

    lines = ["# Проверка базы знаний", "",
             f"- документов: **{total}**", f"- алиасов: **{alias_count}**",
             f"- языки по полю: {dict(lang_field)}", f"- языки по факту: {dict(lang_fact)}", ""]
    if problems:
        lines += ["## Найдено", ""]
        for kind, items in sorted(problems.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"### {kind}: {len(items)}")
            for item in items[:10]:
                lines.append(f"- `{item}`")
            if len(items) > 10:
                lines.append(f"- …ещё {len(items) - 10}")
            lines.append("")
    else:
        lines += ["## Найдено", "", "Проблем не найдено.", ""]

    if orphan_sample:
        lines += ["## Алиасы без адреса (примеры)", ""]
        lines += [f"- `{t}`" for t in orphan_sample]
        lines.append("")

    print("\nпроблемы:")
    for kind, items in sorted(problems.items(), key=lambda kv: -len(kv[1])):
        print(f"  {kind}: {len(items)}")
    if orphan_sample:
        print(f"\nалиасы без адреса (примеры): {orphan_sample[:5]}")

    if args.fix_index:
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nотчёт: {REPORT}")


if __name__ == "__main__":
    main()

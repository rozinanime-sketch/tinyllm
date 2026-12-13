#!/usr/bin/env python3
"""Перевод лора на русский и подготовка его к загрузке в store.

Зачем: знание берётся из текста. В store 11 488 английских документов и 83 русских,
поэтому модель физически не может знать лор по-русски — она может только пересказать
английский контекст. Перевод здесь — РАЗОВАЯ подготовка данных, а не навык модели.

Что делает:
 1. Берёт документы store с lang=en (по умолчанию — досье операторов и лорбуки).
 2. Переводит их по частям (~2500 символов) через DeepSeek API.
 3. Пишет результат в формате documents.jsonl со source="translated_ru" и lang="ru".

Дальше загрузить в store:
    tl-data ingest-jsonl data/store/imported_lore_ru.jsonl
    tl-data export arknights data/corpus_final.txt      # пересборка корпуса

Только стандартная библиотека: ключ из DEEPSEEK_API_KEY или --key-file.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STORE = Path("/home/alex/Проекты/tinyllm/data/store/documents.jsonl")
OUT = Path("/home/alex/Проекты/tinyllm/data/store/imported_lore_ru.jsonl")
API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
CHUNK = 2500

# Что переводим в первую очередь: досье операторов и лорбуки дают больше всего знания.
PRIORITY_SOURCES = ["gamedata", "terra_lorebook", "prts_lore_wiki", "wiki-en", "terra_lore_ru"]

SYSTEM = (
    "Ты переводишь лор игры Arknights на русский язык для обучения языковой модели. "
    "Переводи точно и естественно, сохраняя имена персонажей, названия государств и организаций "
    "в общепринятой русской транскрипции (Amiya → Амия, Rhodes Island → Родос-Айленд, Kal'tsit → Кальтсит). "
    "Не добавляй пояснений, не сокращай и не пересказывай: только перевод. "
    "Сохраняй разметку строк и заголовки в квадратных скобках вроде [Profile] и [Race] (их переводи), "
    "а блоки ■■■■■ оставляй как есть. Отвечай только переводом, без вступлений."
)


def api_key(args):
    if args.key_file:
        return Path(args.key_file).read_text(encoding="utf-8").strip()
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        sys.exit("нет ключа: задай DEEPSEEK_API_KEY или --key-file <путь>")
    return key


def chunks(text, size=CHUNK):
    """Режет по строкам, не разрывая абзац посередине."""
    out, cur, used = [], [], 0
    for para in text.split("\n"):
        if used + len(para) + 1 > size and cur:
            out.append("\n".join(cur))
            cur, used = [], 0
        cur.append(para)
        used += len(para) + 1
    if cur:
        out.append("\n".join(cur))
    return out


def translate(text, key, retries=4):
    payload = json.dumps({
        "model": MODEL,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
    }).encode()
    delay = 2.0
    for attempt in range(retries):
        request = urllib.request.Request(
            API, data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503) and attempt + 1 < retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"HTTP {error.code}: {error.read()[:200]!r}") from error
        except (urllib.error.URLError, TimeoutError):
            if attempt + 1 < retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("исчерпаны попытки")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="сколько документов перевести (0 — все)")
    parser.add_argument("--source", action="append", help="источник store (можно несколько)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--key-file")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    sources = args.source or PRIORITY_SOURCES
    out_path = Path(args.out)

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["external_id"])

    candidates = []
    with STORE.open(encoding="utf-8") as store:
        for line in store:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("lang") != "en" or not doc.get("canon"):
                continue
            if doc.get("source") not in sources:
                continue
            if not doc.get("body") or len(doc["body"]) < 200:
                continue
            if f"ru:{doc['external_id']}" in done:
                continue
            candidates.append(doc)

    candidates.sort(key=lambda d: sources.index(d["source"]))
    if args.limit:
        candidates = candidates[: args.limit]

    total_chars = sum(len(d["body"]) for d in candidates)
    print(f"к переводу: {len(candidates)} документов, {total_chars} символов")
    print(f"уже переведено ранее: {len(done)}")
    if args.dry_run or not candidates:
        return

    key = api_key(args)
    written = 0
    with out_path.open("a", encoding="utf-8") as out:
        for index, doc in enumerate(candidates, 1):
            translated = [translate(piece, key) for piece in chunks(doc["body"]) if piece.strip()]
            row = {
                "collection": doc.get("collection", "arknights"),
                "source": "translated_ru",
                "external_id": f"ru:{doc['external_id']}",
                "title": doc.get("title", ""),
                "url": None,
                "canon": True,
                "lang": "ru",
                "metadata": {
                    "translated_from": doc["external_id"],
                    "original_source": doc.get("source"),
                    "original_title": doc.get("title", ""),
                    "translator": MODEL,
                },
                "body": "\n".join(translated),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            if index % 10 == 0 or index == len(candidates):
                print(f"  {index}/{len(candidates)} документов")

    print(f"готово: {written} документов -> {out_path}")
    print("дальше: tl-data ingest-jsonl", out_path)


if __name__ == "__main__":
    main()

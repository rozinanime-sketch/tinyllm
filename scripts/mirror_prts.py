#!/usr/bin/env python3
"""Сырое зеркало PRTS (prts.wiki) — «коробка» без фильтров.

Принцип: здесь НИЧЕГО не чистится и не отбрасывается. Сохраняется викитекст страницы
как есть, чтобы любую фильтрацию потом можно было переиграть, не качая заново.
Очистка и отбор — отдельный шаг (curate_prts.py), который это зеркало только читает.

    python3 scripts/mirror_prts.py                # полное зеркало (можно прерывать)
    python3 scripts/mirror_prts.py --limit 50     # пробный прогон

Файлы:
    data/raw/prts-live/index.jsonl   — список страниц: title, pageid, length, touched
    data/raw/prts-live/pages.jsonl   — викитекст: title, pageid, revid, timestamp, wikitext

Повторный запуск продолжает с места остановки: уже скачанные страницы пропускаются.
Только стандартная библиотека.
"""
import argparse
import fcntl
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://prts.wiki/api.php"
ROOT = Path("/home/alex/Проекты/tinyllm/data/raw/prts-live")
USER_AGENT = "tinyllm-data/0.1 (personal non-commercial project; lore research)"
PAUSE = 0.5


def acquire_lock(root):
    """Замок от второго запуска: два процесса писали в один файл и давали дубли."""
    lock_path = root / "mirror.lock"
    handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"зеркало уже запущено: замок {lock_path} занят", file=sys.stderr)
        sys.exit(1)
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def dedupe_pages(pages_path):
    """Убирает повторные строки по title, оставляя последнюю (самую свежую) версию."""
    if not pages_path.exists():
        return 0, 0
    keep = {}
    total = 0
    for line in pages_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        keep[record.get("title")] = line
    tmp = pages_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for line in keep.values():
            out.write(line + "\n")
    os.replace(tmp, pages_path)
    return len(keep), total - len(keep)


def api(params, retries=4):
    query = urllib.parse.urlencode({"format": "json", **params})
    delay = 2.0
    for attempt in range(retries):
        request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read())
        except Exception as error:  # сеть и 429 — ждём и пробуем снова
            if attempt + 1 == retries:
                raise
            print(f"   повтор после ошибки: {error}", file=sys.stderr)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def list_pages(index_path, limit):
    """Все страницы основного пространства имён; результат дописывается в index.jsonl."""
    seen = set()
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["title"])
    print(f"в индексе уже {len(seen)} страниц")

    total = 0
    cont = None
    with index_path.open("a", encoding="utf-8") as index:
        while True:
            params = {"action": "query", "list": "allpages", "apnamespace": 0, "aplimit": 500,
                        "apfilterredir": "nonredirects"}
            if cont:
                params["apcontinue"] = cont
            data = api(params)
            batch = data["query"]["allpages"]
            for page in batch:
                if page["title"] in seen:
                    continue
                index.write(json.dumps(page, ensure_ascii=False) + "\n")
                seen.add(page["title"])
                total += 1
                if limit and total >= limit:
                    index.flush()
                    print(f"добавлено в индекс: {total}")
                    return total
            index.flush()
            print(f"  индекс: {len(seen)} страниц")
            cont = data.get("continue", {}).get("apcontinue")
            if not cont:
                return total
            time.sleep(PAUSE)


def fetch_wikitext(pages_path, titles, limit):
    have = set()
    if pages_path.exists():
        for line in pages_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                have.add(json.loads(line)["title"])
    todo = [t for t in titles if t not in have]
    if limit:
        todo = todo[:limit]
    print(f"к скачиванию: {len(todo)} страниц (уже есть {len(have)})")

    with pages_path.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), 50):
            batch = todo[start:start + 50]
            data = api({"action": "query", "prop": "revisions", "rvprop": "content|ids|timestamp",
                        "rvslots": "main", "titles": "|".join(batch)})
            got = 0
            for page in data["query"]["pages"].values():
                revision = (page.get("revisions") or [{}])[0]
                text = revision.get("slots", {}).get("main", {}).get("*")
                if text is None:
                    continue  # страница-редирект или пустая
                out.write(json.dumps({
                    "title": page["title"],
                    "pageid": page.get("pageid"),
                    "revid": revision.get("revid"),
                    "timestamp": revision.get("timestamp"),
                    "wikitext": text,
                }, ensure_ascii=False) + "\n")
                got += 1
            out.flush()
            print(f"  скачано {start + len(batch)}/{len(todo)} (в батче {got})")
            time.sleep(PAUSE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="сколько страниц (0 — все)")
    parser.add_argument("--reindex", action="store_true", help="перечитать список страниц")
    parser.add_argument("--dedupe", action="store_true", help="убрать дубли в pages.jsonl и выйти")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.jsonl"
    pages_path = root / "pages.jsonl"

    lock = acquire_lock(root)  # noqa: F841 — держим файл открытым до конца процесса
    if args.dedupe:
        kept, removed = dedupe_pages(pages_path)
        print(f"дедуп: осталось {kept} страниц, убрано {removed} дублей")
        return

    print("=== индекс страниц PRTS ===")
    # Перечитывать индекс заново незачем: он уже есть, а обход 24 тысяч страниц
    # на каждом перезапуске занимает минуты. --reindex заставляет обновить его.
    if index_path.exists() and index_path.stat().st_size > 0 and not args.reindex:
        print(f"индекс уже есть: {sum(1 for _ in index_path.open(encoding='utf-8'))} страниц")
    else:
        list_pages(index_path, args.limit)
    titles = [json.loads(line)["title"] for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    print("\n=== викитекст ===")
    fetch_wikitext(pages_path, titles, args.limit)

    size = pages_path.stat().st_size if pages_path.exists() else 0
    n = sum(1 for _ in pages_path.open(encoding="utf-8")) if pages_path.exists() else 0
    print(f"\nзеркало: {n} страниц, {size / 1e6:.1f} МБ в {pages_path}")
    print("дальше: python3 scripts/curate_prts.py   (чистка и отбор — отдельным шагом)")


if __name__ == "__main__":
    main()

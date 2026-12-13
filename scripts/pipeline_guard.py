#!/usr/bin/env python3
"""Журнал прогонов, гейты качества и манифест сборки для конвейера tinyllm.

Зачем это нужно
---------------
У конвейера не было памяти: после пересборки корпуса нельзя было ответить, когда
она была, с какими числами прошла и что именно изменилось. Три вещи закрывают это:

* журнал    — ``data/pipeline_runs.jsonl``: строка на старт и строка на финиш прогона;
* гейты     — пороги, которые останавливают сборку, если данные испортились;
* манифест  — ``data/builds/<run_id>/manifest.json`` с хешами входов и выходов.

Журнал намеренно append-only: прогон, который упал, оставляет запись ``running``
без финиша — это и есть сигнал «здесь что-то сломалось».

Только стандартная библиотека Python.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/alex/Проекты/tinyllm")
DATA = ROOT / "data"
JOURNAL = DATA / "pipeline_runs.jsonl"
BUILDS = DATA / "builds"
LATEST = BUILDS / "latest.json"

# Жёсткие гейты: нарушение останавливает сборку.
HARD_GATES = {
    "min_documents": 20_000,
    "max_broken_lines": 0,
    "max_empty_documents": 0,
    "max_duplicate_keys": 0,
}

# Мягкие гейты: предупреждение, сборка продолжается.
SOFT_GATES = {
    "min_ru_share": 0.01,
    "max_zh_share": 0.60,
    "max_refusal_share": 0.15,
}

REFUSAL_MARKERS = (
    "В источниках нет ответа",
    "The sources do not contain the answer",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{os.urandom(2).hex()}"


def sha256(path: Path) -> str:
    """Потоковый SHA-256: файл не читается в память целиком."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_info(path: Path) -> dict:
    """Сведения о входе или выходе. Каталог (например, tokens-v5) хешируется по файлам."""
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_dir():
        files = sorted(item for item in path.rglob("*") if item.is_file())
        digest = hashlib.sha256()
        total = 0
        for item in files:
            digest.update(item.name.encode("utf-8"))
            digest.update(sha256(item).encode("ascii"))
            total += item.stat().st_size
        return {
            "path": str(path),
            "exists": True,
            "bytes": total,
            "sha256": digest.hexdigest(),
            "files": len(files),
        }
    return {
        "path": str(path),
        "exists": True,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


# ---------------------------------------------------------------- журнал

def journal_append(record: dict) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def journal_start(run_id: str, args: dict) -> None:
    journal_append({
        "run_id": run_id,
        "event": "start",
        "at": now(),
        "status": "running",
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "args": args,
    })


def journal_finish(run_id: str, status: str, steps: list[dict], error: str | None = None) -> None:
    record = {
        "run_id": run_id,
        "event": "finish",
        "at": now(),
        "status": status,
        "steps": steps,
    }
    if error:
        record["error"] = error[:2000]
    journal_append(record)


# ---------------------------------------------------------------- гейты

def gate(name: str, value, limit, kind: str, message: str, hard: bool = True) -> dict:
    """kind='min' — значение не меньше limit; kind='max' — не больше."""
    ok = value >= limit if kind == "min" else value <= limit
    return {
        "gate": name, "value": value, "limit": limit, "kind": kind,
        "hard": hard, "ok": ok, "message": message,
    }


def corpus_gates(metrics: dict) -> list[dict]:
    total = max(metrics.get("documents", 0), 1)
    per_lang = metrics.get("per_lang", {})
    return [
        gate("min_documents", metrics.get("documents", 0), HARD_GATES["min_documents"], "min",
             "документов в корпусе"),
        gate("max_broken_lines", metrics.get("broken_lines", 0), HARD_GATES["max_broken_lines"], "max",
             "битых строк в store"),
        gate("max_empty_documents", metrics.get("empty_documents", 0), HARD_GATES["max_empty_documents"], "max",
             "пустых документов"),
        gate("max_duplicate_keys", metrics.get("duplicate_keys", 0), HARD_GATES["max_duplicate_keys"], "max",
             "дублей ключей в store"),
        gate("min_ru_share", round(per_lang.get("ru", 0) / total, 4), SOFT_GATES["min_ru_share"], "min",
             "доля русского в корпусе", hard=False),
        gate("max_zh_share", round(per_lang.get("zh", 0) / total, 4), SOFT_GATES["max_zh_share"], "max",
             "доля китайского в корпусе", hard=False),
    ]


def sft_metrics(path: Path) -> dict:
    """Метрики SFT: доля отказов и доля точных повторов ответов."""
    rows = refusal = duplicate = 0
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            answer = (row.get("answer") or "").strip()
            if any(marker in answer for marker in REFUSAL_MARKERS):
                refusal += 1
            digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicate += 1
            else:
                seen.add(digest)
    return {
        "rows": rows,
        "refusal_share": round(refusal / max(rows, 1), 4),
        "duplicate_share": round(duplicate / max(rows, 1), 4),
    }


def sft_gates(metrics: dict) -> list[dict]:
    return [
        gate("max_refusal_share", metrics.get("refusal_share", 0), SOFT_GATES["max_refusal_share"], "max",
             "доля отказов в SFT", hard=False),
        gate("max_duplicate_share", metrics.get("duplicate_share", 0), 0.30, "max",
             "доля точных повторов ответов", hard=False),
    ]


def hard_failures(results: list[dict]) -> list[dict]:
    return [item for item in results if item["hard"] and not item["ok"]]


def report_gates(results: list[dict]) -> None:
    for item in results:
        mark = "OK  " if item["ok"] else ("FAIL" if item["hard"] else "WARN")
        print(f"   [{mark}] {item['gate']}: {item['value']} (лимит {item['kind']} {item['limit']}) — {item['message']}")


# ---------------------------------------------------------------- манифест

def write_manifest(run_id: str, inputs: list[Path], outputs: list[Path],
                   metrics: dict, gates: list[dict]) -> Path:
    folder = BUILDS / run_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id,
        "created_at": now(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "inputs": [file_info(path) for path in inputs],
        "outputs": [file_info(path) for path in outputs],
        "metrics": metrics,
        "gates": gates,
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    path = folder / "manifest.json"
    path.write_text(text, encoding="utf-8")
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(text, encoding="utf-8")
    return path


def read_journal(limit: int = 20) -> list[dict]:
    """Последние записи журнала — для быстрой проверки без jq."""
    if not JOURNAL.exists():
        return []
    lines = JOURNAL.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[-limit:] if line.strip()]


if __name__ == "__main__":
    for record in read_journal():
        steps = record.get("steps") or []
        summary = ", ".join(f"{step.get('step')}" for step in steps) or "-"
        print(f"{record.get('at')}  {record.get('run_id')}  {record.get('status'):9}  {summary}")

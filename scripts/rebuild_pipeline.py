#!/usr/bin/env python3
"""Один вход в конвейер tinyllm: store -> корпус -> гейты -> токены -> журнал и манифест.

Зачем: ручная сборка корпуса и токенов не оставляла следов — нельзя было сказать,
когда собрался корпус, с какими числами и из какой версии store. Скрипт ведёт всю
цепочку, проверяет данные гейтами и записывает журнал прогона и манифест с хешами.

    python3 scripts/rebuild_pipeline.py --dry-run     # план и гейты, ничего не пишет
    python3 scripts/rebuild_pipeline.py --skip-tokens # корпус + гейты, без токенов
    python3 scripts/rebuild_pipeline.py               # корпус + токены
    python3 scripts/rebuild_pipeline.py --vocab 16384 # плюс обучить токенизатор

Только стандартная библиотека Python; Rust-часть собирается карго проекта.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_guard as guard  # noqa: E402

ROOT = Path("/home/alex/Проекты/tinyllm")
DATA = ROOT / "data"
STORE = DATA / "store" / "documents.jsonl"
ALIASES = DATA / "store" / "aliases.jsonl"
CORPUS = DATA / "corpus_final.txt"
REPORT = DATA / "corpus_final_report.md"
ARCHIVE = DATA / "archive" / "corpora-before"
SFT_TRAIN = DATA / "sft-v14" / "train.jsonl"

LANGS = {"en", "ru", "zh"}
MIN_CHARS, MAX_CHARS = 40, 100_000
EOT = "<|endoftext|>"
MARKUP = re.compile(
    r"</?[a-zA-Z][^<>]{0,40}>"          # HTML-подобные теги
    r"|\[\[[^\]]{0,60}\]\]"              # вики-ссылки
    r"|\{\{[^}]{0,80}\}\}"               # вики-шаблоны
)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def step(title):
    print(f"\n=== {title}")


def run(cmd, dry):
    print("   $", " ".join(cmd))
    if dry:
        return
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"команда завершилась с кодом {result.returncode}: {' '.join(cmd)}")


def is_broken(text):
    return bool(CONTROL.search(text)) or "\ufffd" in text


def rebuild_corpus(dry):
    """Собирает корпус из store и возвращает метрики для гейтов."""
    step("корпус из store")
    if not STORE.exists():
        raise RuntimeError(f"нет {STORE}")

    kept, dropped = [], Counter()
    per_lang = Counter()
    broken_lines = empty_documents = duplicate_keys = 0
    seen_keys = set()

    with STORE.open(encoding="utf-8") as store:
        for line in store:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                broken_lines += 1
                continue

            key = (doc.get("collection"), doc.get("lang"), doc.get("external_id"))
            if key in seen_keys:
                duplicate_keys += 1
            else:
                seen_keys.add(key)

            if not doc.get("canon"):
                dropped["не canon"] += 1
                continue

            body = MARKUP.sub(" ", doc.get("body") or "")
            if not body.strip():
                empty_documents += 1
                continue
            if is_broken(body):
                dropped["битый мусор"] += 1
                continue
            if len(body) < MIN_CHARS:
                dropped["короче минимума"] += 1
                continue
            if len(body) > MAX_CHARS:
                body = body[:MAX_CHARS]
                dropped["обрезано до максимума"] += 1

            kept.append(body)
            per_lang[doc.get("lang", "?")] += 1

    chars = sum(len(body) for body in kept)
    metrics = {
        "documents": len(kept),
        "chars": chars,
        "per_lang": dict(per_lang),
        "dropped": dict(dropped),
        "broken_lines": broken_lines,
        "empty_documents": empty_documents,
        "duplicate_keys": duplicate_keys,
    }
    print(f"   документов: {len(kept)}, символов: {chars}")
    print(f"   языки: {dict(per_lang.most_common())}")
    print(f"   отброшено: {dict(dropped.most_common())}")

    if dry:
        print("   (dry-run: файл не пишется)")
        return metrics

    with CORPUS.open("w", encoding="utf-8") as out:
        for body in kept:
            out.write(body + EOT + "\n")

    lines = [
        "# Корпус, пересобранный из store",
        "",
        f"- источник: `{STORE}`",
        f"- документов: **{len(kept)}**",
        f"- символов: **{chars}**",
        f"- размер: **{CORPUS.stat().st_size / 1e6:.1f} МБ**",
        "",
        "## По языкам",
        "",
    ]
    for lang, count in per_lang.most_common():
        lines.append(f"- `{lang}`: {count} ({count / max(len(kept), 1) * 100:.1f}%)")
    lines += ["", "## Отброшено", ""]
    for reason, count in dropped.most_common():
        lines.append(f"- {reason}: {count}")
    if not dropped:
        lines.append("- ничего")
    lines += [
        "",
        "## Целостность",
        "",
        f"- битых строк JSON: {broken_lines}",
        f"- пустых документов: {empty_documents}",
        f"- дублей ключей (collection, lang, external_id): {duplicate_keys}",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"   записано: {CORPUS.name} и {REPORT.name}")
    return metrics


def archive_old_corpora(dry):
    step("старые выгрузки в архив")
    old = [path for path in DATA.glob("arknights_corpus*.txt") if path.is_file()]
    if not old:
        print("   нечего архивировать")
        return
    for path in old:
        print(f"   {path.name} -> {ARCHIVE.relative_to(ROOT)}/")
        if not dry:
            ARCHIVE.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(ARCHIVE / path.name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="показать план, ничего не писать")
    parser.add_argument("--vocab", type=int, default=0, help="обучить токенизатор такого размера")
    parser.add_argument("--tokenizer", default="data/models/arknights-v3-8k.bpe")
    parser.add_argument("--tokens-out", default="data/tokens-v5")
    parser.add_argument("--skip-tokens", action="store_true")
    args = parser.parse_args()
    dry = args.dry_run

    run_id = guard.new_run_id()
    steps: list[dict] = []
    if not dry:
        guard.journal_start(run_id, vars(args))

    try:
        archive_old_corpora(dry)
        metrics = rebuild_corpus(dry)
        steps.append({"step": "corpus", **metrics})

        step("гейты качества")
        gates = guard.corpus_gates(metrics)
        guard.report_gates(gates)
        failures = guard.hard_failures(gates)
        if failures:
            raise RuntimeError("жёсткие гейты не пройдены: " + ", ".join(item["gate"] for item in failures))

        if SFT_TRAIN.exists():
            step("гейты SFT")
            sft = guard.sft_metrics(SFT_TRAIN)
            sft_gates = guard.sft_gates(sft)
            guard.report_gates(sft_gates)
            steps.append({"step": "sft", **sft})

        tokenizer = Path(args.tokenizer)
        if args.vocab:
            step(f"токенизатор на {args.vocab}")
            tokenizer = DATA / "models" / f"arknights-{args.vocab // 1000}k.bpe"
            run(["cargo", "run", "-q", "--release", "-p", "tl-tokenizer", "--",
                 "train", str(CORPUS), str(tokenizer), str(args.vocab)], dry)

        outputs = [CORPUS]
        if not args.skip_tokens:
            step("токены из корпуса")
            run(["cargo", "run", "-q", "--release", "-p", "tl-train", "--",
                 "prepare", str(CORPUS), str(tokenizer), str(args.tokens_out)], dry)
            token_dir = Path(args.tokens_out)
            outputs.append(token_dir)
            if not dry:
                files = sorted(item for item in token_dir.rglob("*") if item.is_file()) if token_dir.exists() else []
                steps.append({
                    "step": "tokens",
                    "path": str(token_dir),
                    "files": len(files),
                    "bytes": sum(item.stat().st_size for item in files),
                })

        step("дедуп SFT")
        dedup = ROOT / "scripts" / "dedup_sft.py"
        if dedup.exists():
            run(["python3", str(dedup), "--dry-run"], dry)
        else:
            print("   пропущено: нет scripts/dedup_sft.py")

        if not dry:
            manifest = guard.write_manifest(
                run_id,
                inputs=[STORE, ALIASES, tokenizer],
                outputs=outputs,
                metrics={"corpus": metrics},
                gates=gates,
            )
            print(f"\n   манифест: {manifest}")
            guard.journal_finish(run_id, "success", steps)
            print(f"   журнал: {guard.JOURNAL}")
        print(f"\nготово, run_id {run_id}")
    except Exception as error:  # noqa: BLE001 — журнал должен зафиксировать любую причину
        if not dry:
            guard.journal_finish(run_id, "failed", steps, str(error))
        print(f"\nОШИБКА: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Post-process SFT dataset: translate English answer texts in Russian examples.

Usage:
    python3 scripts/translate_sft.py data/sft-v13 data/sft-v14-ru

Phase 1: Extract unique EN texts → cache file (translations.json)
Phase 2: Apply cached translations to train/eval.jsonl

The cache lets you restart without re-translating.
"""

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

CACHE_FILE = "translations_cache.json"


CLIENTS = ["dict-chrome-ex", "gtx"]


def google_translate(text: str, sl="en", tl="ru") -> str:
    for client in CLIENTS:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client={client}&sl={sl}&tl={tl}&dt=t&q=" + urllib.parse.quote(text)
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            },
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=15) as res:
                    data = json.loads(res.read().decode())
                return "".join(p[0] for p in data[0] if p[0])
            except Exception as e:
                time.sleep(1.0)
    return text


DELIMITER = " <|SEP|> "
BATCH_CHARS = 2000


def translate_batch(texts: list[str], cache: dict[str, str], cache_path: Path = None) -> dict[str, str]:
    """Translate texts not in cache, return updated cache."""
    to_translate = [t for t in texts if t not in cache and len(t) > 10]
    if not to_translate:
        return cache

    print(f"  Translating {len(to_translate)} new texts...", flush=True)

    batch = []
    batch_len = 0
    done = 0

    def flush_batch():
        nonlocal done
        if not batch:
            return
        payload = DELIMITER.join(batch)
        translated = google_translate(payload)
        parts = [p.strip() for p in translated.split("<|SEP|>")]
        if len(parts) == len(batch):
            for orig, trans in zip(batch, parts):
                cache[orig] = trans
        else:
            for orig in batch:
                cache[orig] = google_translate(orig)
                time.sleep(0.1)
        done += len(batch)
        if cache_path:
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        if done % 25 == 0 or done == len(to_translate):
            print(f"    {done}/{len(to_translate)} translated (total cache: {len(cache)})", flush=True)
        batch.clear()

    for t in to_translate:
        if batch and batch_len + len(t) + len(DELIMITER) > BATCH_CHARS:
            flush_batch()
            batch_len = 0
            time.sleep(0.4)

        batch.append(t)
        batch_len += len(t) + len(DELIMITER)

    flush_batch()
    return cache


def extract_texts(examples: list[dict]) -> tuple[set[str], set[str]]:
    """Extract unique English texts from Russian answers.

    Returns (profile_sentences, summary_sentences).
    """
    profiles = set()
    summaries = set()

    for ex in examples:
        if ex.get("lang") != "ru":
            continue
        ans = ex["answer"]
        kind = ex["kind"]

        if kind == "who_is":
            # "Name (Class) — ENGLISH SENTENCE [{i}]"
            parts = ans.split(" — ", 1)
            if len(parts) == 2:
                sent = parts[1].rsplit(" [", 1)[0].strip()
                if sent and any(c.isascii() and c.isalpha() for c in sent):
                    profiles.add(sent)

        elif kind == "summary":
            # "Кратко: ENGLISH_TEXT [{i}]"
            if ans.startswith("Кратко: "):
                sent = ans[len("Кратко: "):].rsplit(" [", 1)[0].strip()
                if sent and any(c.isascii() and c.isalpha() for c in sent):
                    summaries.add(sent)

        elif kind in ("module", "enemy"):
            # "Кратко: ENGLISH_TEXT [{i}]"
            if ans.startswith("Кратко: "):
                sent = ans[len("Кратко: "):].rsplit(" [", 1)[0].strip()
                if sent and any(c.isascii() and c.isalpha() for c in sent):
                    summaries.add(sent)

        elif kind == "skill":
            # "Кратко: ENGLISH_TEXT [{i}]"
            if ans.startswith("Кратко: "):
                sent = ans[len("Кратко: "):].rsplit(" [", 1)[0].strip()
                if sent and any(c.isascii() and c.isalpha() for c in sent):
                    summaries.add(sent)

        elif kind == "who_said":
            # "Это говорит Name [{i}]." — already Russian, skip
            pass

    return profiles, summaries


def apply_translations(examples: list[dict], cache: dict[str, str]) -> list[dict]:
    """Apply cached translations to Russian examples."""
    result = []
    for ex in examples:
        if ex.get("lang") != "ru":
            result.append(ex)
            continue

        ex = dict(ex)  # shallow copy
        ans = ex["answer"]
        kind = ex["kind"]

        if kind == "who_is":
            parts = ans.split(" — ", 1)
            if len(parts) == 2:
                sent = parts[1].rsplit(" [", 1)[0].strip()
                if sent in cache:
                    ref = parts[1].rsplit(" [", 1)
                    ref_num = f" [{ref[1]}" if len(ref) == 2 else ""
                    ex["answer"] = f"{parts[0]} — {cache[sent]}{ref_num}"

        elif kind in ("summary", "module", "enemy", "skill"):
            if ans.startswith("Кратко: "):
                rest = ans[len("Кратко: "):]
                parts = rest.rsplit(" [", 1)
                sent = parts[0].strip()
                if sent in cache:
                    ref = f" [{parts[1]}" if len(parts) == 2 else ""
                    ex["answer"] = f"Кратко: {cache[sent]}{ref}"

        result.append(ex)
    return result


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <input_dir> <output_dir>")
        sys.exit(1)

    in_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = out_dir / CACHE_FILE

    # Load cache
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(cache)} cached translations from {cache_path}")

    # Load examples
    examples = []
    for fname in ("train.jsonl", "eval.jsonl"):
        path = in_dir / fname
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    ex = json.loads(line)
                    ex["_file"] = fname
                    examples.append(ex)
    print(f"Loaded {len(examples)} examples from {in_dir}")

    # Phase 1: Extract and translate
    profiles, summaries = extract_texts(examples)
    all_texts = profiles | summaries
    print(f"Unique EN texts to translate: {len(all_texts)} (profiles: {len(profiles)}, summaries: {len(summaries)})")
    already = sum(1 for t in all_texts if t in cache)
    print(f"  Already cached: {already}, need to translate: {len(all_texts) - already}")

    cache = translate_batch(list(all_texts), cache, cache_path=cache_path)

    # Save cache
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(cache)} translations to {cache_path}")

    # Phase 2: Apply translations
    translated = apply_translations(examples, cache)

    # Write output
    writers = {}
    for ex in translated:
        fname = ex.pop("_file", "train.jsonl")
        if fname not in writers:
            writers[fname] = open(out_dir / fname, "w", encoding="utf-8")
        writers[fname].write(json.dumps({k: v for k, v in ex.items()}, ensure_ascii=False) + "\n")

    for w in writers.values():
        w.close()

    # Stats
    ru_count = sum(1 for ex in translated if ex.get("lang") == "ru")
    print(f"\nDone! {len(translated)} examples written to {out_dir} ({ru_count} Russian)")


if __name__ == "__main__":
    main()

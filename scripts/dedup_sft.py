#!/usr/bin/env python3
"""Дедуп SFT для tinyllm.

Порядок (важен: отказы режем первыми, иначе общий лимит копий ответа
сметает их подчистую и долю отказов становится невозможно выставить).

 1. Схлопывает ПОЛНЫЕ дубли чанков контекста (сравнение без номера `[N] `),
    перенумеровывает ссылки [N] в ответе и поле gold.
 2. Убирает полные дубли (prompt, answer).
 3. Срезает шаблонные отказы «в источниках нет ответа» до доли REFUSAL_RATIO.
 4. Ограничивает копии одинакового ответа (MAX_ANSWER_COPIES) — кроме отказов.
 5. Отбрасывает lang=ru, где в ответе меньше RU_MIN_CYR кириллицы.
 6. Возвращает по одной записи каждой сущности, которую иначе потеряли.

Формат на выходе тот же: 6 ключей {answer, entity, gold, kind, lang, prompt}.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path("/home/alex/Проекты/tinyllm/data/sft-v14")
DST = Path("/home/alex/Проекты/tinyllm/data/sft-v15")
DRY = "--dry-run" in sys.argv

MAX_ANSWER_COPIES = 3
REFUSAL_RATIO = 0.06
RU_MIN_CYR = 0.2

REFUSAL_MARKERS = ("в источниках нет ответа", "sources do not contain the answer")
CHUNK_RE = re.compile(r"^\[(\d+)\] ")
CITE_RE = re.compile(r"\[(\d+)\]")
CYR = re.compile(r"[\u0400-\u04FF]")
CJK = re.compile(r"[\u4E00-\u9FFF]")
LAT = re.compile(r"[A-Za-z]")


def cyr_share(text):
    letters = [c for c in text if c.isalpha()]
    return len(CYR.findall(text)) / len(letters) if letters else 0.0


def detect_lang(text):
    c, k, l = len(CYR.findall(text)), len(CJK.findall(text)), len(LAT.findall(text))
    if k > c and k > l:
        return "zh"
    if c > l:
        return "ru"
    return "en"


def parse_chunks(prompt):
    """[(номер, текст_без_номера)] или None, если промпт не в формате контекста."""
    if not prompt.startswith("<|context|>"):
        return None
    user_at = prompt.find("<|user|>")
    if user_at < 0:
        return None
    ctx = prompt[len("<|context|>"):user_at].lstrip("\n")
    chunks, cur = [], None
    for line in ctx.split("\n"):
        m = CHUNK_RE.match(line)
        if m:
            if cur is not None:
                chunks.append(cur)
            cur = [int(m.group(1)), [line[m.end():]]]
        elif cur is not None:
            cur[1].append(line)
        elif line.strip():
            return None
    if cur is not None:
        chunks.append(cur)
    return [(n, "\n".join(lines)) for n, lines in chunks] or None


def dedupe_context(prompt, answer, gold):
    chunks = parse_chunks(prompt)
    if chunks is None:
        return prompt, answer, gold, 0
    user_at = prompt.find("<|user|>")
    head = prompt[:prompt.find("\n", len("<|context|>")) + 1] if "<|context|>\n" in prompt else "<|context|>\n"
    tail = prompt[user_at:]

    seen, kept, mapping = {}, [], {}
    for old_n, text in chunks:
        key = text.rstrip()
        if key in seen:
            mapping[old_n] = seen[key]
            continue
        new_n = len(kept) + 1
        seen[key] = new_n
        mapping[old_n] = new_n
        kept.append((new_n, key))
    removed = len(chunks) - len(kept)
    if removed == 0:
        return prompt, answer, gold, 0

    ctx = "\n".join(f"[{n}] {t}" for n, t in kept)
    new_prompt = f"{head}{ctx}\n{tail}"
    new_answer = CITE_RE.sub(lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else m.group(0), answer)
    new_gold = mapping.get(gold, gold) if gold else 0
    return new_prompt, new_answer, new_gold, removed


def is_refusal(row):
    return row.get("gold", 0) == 0 and any(m in row["answer"].lower() for m in REFUSAL_MARKERS)


def process(rows, name, stages):
    out = []

    for row in rows:
        prompt, answer, gold, removed = dedupe_context(row["prompt"], row["answer"], row.get("gold", 0))
        if removed:
            stages["1_контекст: записей с дублями"] += 1
            stages["1_контекст: чанков убрано"] += removed
        out.append(dict(row, prompt=prompt, answer=answer, gold=gold))

    seen, uniq = set(), []
    for row in out:
        key = (row["prompt"], row["answer"])
        if key in seen:
            stages["2_полные дубли (prompt,answer)"] += 1
            continue
        seen.add(key)
        uniq.append(row)
    out = uniq

    if name == "train":
        refusals = [r for r in out if is_refusal(r)]
        limit = int(len(out) * REFUSAL_RATIO)
        if len(refusals) > limit:
            by_lang = defaultdict(list)
            for r in refusals:
                by_lang[r.get("lang", "en")].append(r)
            keep = set()
            for items in by_lang.values():
                quota = max(1, limit * len(items) // len(refusals))
                keep.update(id(r) for r in items[:quota])
            before = len(out)
            out = [r for r in out if not is_refusal(r) or id(r) in keep]
            stages["3_отказы срезаны до доли"] = before - len(out)

        counts, kept = Counter(), []
        for row in out:
            if is_refusal(row):          # отказы уже ограничены по доле
                kept.append(row)
                continue
            k = row["answer"]
            if counts[k] >= MAX_ANSWER_COPIES:
                stages["4_копии ответа сверх 3"] += 1
                continue
            counts[k] += 1
            kept.append(row)
        out = kept

        kept = []
        for row in out:
            if row.get("lang") == "ru" and cyr_share(row["answer"]) < RU_MIN_CYR:
                stages["5_lang=ru без кириллицы"] += 1
                continue
            kept.append(row)
        out = kept

        have = {r.get("entity") for r in out}
        dropped = [r for r in uniq if r.get("entity") and r["entity"] not in have]
        restored = {}
        for row in dropped:
            if row["entity"] not in restored:
                restored[row["entity"]] = row
        if restored:
            stages["6_сущностей возвращено ради покрытия"] = len(restored)
            out.extend(restored.values())

    return out


def main():
    stages = Counter()
    result = {}
    for name in ("train", "eval"):
        rows = [json.loads(l) for l in (SRC / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out = process(rows, name, stages)
        result[name] = out
        before = {r.get("entity") for r in rows if r.get("entity")}
        after = {r.get("entity") for r in out if r.get("entity")}
        print(f"\n== {name}: {len(rows)} -> {len(out)} ({len(out)/len(rows)*100:.1f}%)")
        print(f"   ответы по факту: {dict(Counter(detect_lang(r['answer']) for r in out))}")
        print(f"   сущности: {len(after)} из {len(before)}, потеряно {len(before - after)}")
        print(f"   средняя длина промпта: {sum(len(r['prompt']) for r in out)/len(out):.0f} символов (было {sum(len(r['prompt']) for r in rows)/len(rows):.0f})")
        print(f"   отказов: {sum(1 for r in out if is_refusal(r))} ({sum(1 for r in out if is_refusal(r))/len(out)*100:.1f}%)")

    print("\n== этапы очистки")
    for k, v in stages.items():
        print(f"   {k}: {v}")

    if DRY:
        print("\n--dry-run: файлы не записаны")
        return

    DST.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        path = DST / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"записано: {path} ({len(rows)} строк)")


if __name__ == "__main__":
    main()

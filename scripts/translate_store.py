#!/usr/bin/env python3
"""Translate data/store/documents.jsonl → data/store_ru/documents.jsonl.

Only translates operator_file, character, faction, location, and world_tip documents.
Stories, enemies, items etc. stay in English (search is English, only answers are Russian).

The translation is rule-based for structured fields + Google Translate for profiles/bios.
Character names are NOT translated (left in English) — they're proper nouns used in search.
"""

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# 1. Load EN→RU name table from the wiki Lua module
# ──────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
LUA_PATH = PROJECT / "data" / "raw" / "ruwiki" / "character_ru.lua"

def load_name_table() -> dict[str, str]:
    """Parse Module:Character/ru Lua table."""
    names = {}
    with open(LUA_PATH, encoding="utf-8") as f:
        text = f.read()
    for m in re.finditer(r'\["(.*?)"\]\s*=\s*\{name\s*=\s*"(.*?)"', text):
        en, ru = m.group(1).replace('\\"', '"'), m.group(2).replace('\\"', '"')
        if ru and ru != en and any("\u0400" <= c <= "\u04ff" for c in ru):
            names[en] = ru
    return names

NAME_TABLE = load_name_table()
print(f"[translate_store] Loaded {len(NAME_TABLE)} EN→RU names from {LUA_PATH.name}")

# ──────────────────────────────────────────────────────────────────────────────
# 2. Canonical translations for field names and values
# ──────────────────────────────────────────────────────────────────────────────

FIELD_NAME_RU = {
    "Basic Info": "Основная информация",
    "Code Name": "Позывной",
    "Gender": "Пол",
    "Combat Experience": "Боевой опыт",
    "Place of Birth": "Место рождения",
    "Date of Birth": "Дата рождения",
    "Race": "Раса",
    "Height": "Рост",
    "Infection Status": "Статус заражения",
    "Physical Strength": "Физическая сила",
    "Mobility": "Мобильность",
    "Physical Resilience": "Физическая выносливость",
    "Tactical Acumen": "Тактическое мышление",
    "Combat Skill": "Боевые навыки",
    "Originium Arts Assimilation": "Усвоение искусств Оригиниума",
    "Profile": "Профиль",
    "Clinical Analysis": "Клинический анализ",
    "Cell-Originium Assimilation": "Клеточная ассимиляция Оригиниума",
    "Blood Originium-Crystal Density": "Плотность кристаллов Оригиниума в крови",
    "Physical Exam": "Физический осмотр",
    "Full Name": "Полное имя",
    "Age": "Возраст",
    "Affiliation": "Принадлежность",
    "Family": "Семья",
    "Background": "Биография",
    "Overview": "Обзор",
    "Name": "Название",
    "Chinese Name": "Китайское название",
    "Type": "Тип",
    "Leader": "Лидер",
    "Part of": "Часть",
    "Status": "Статус",
    "Demonym": "Дем. название",
    "Head of State": "Глава государства",
    "Capital": "Столица",
    "Military": "Армия",
    "Currency": "Валюта",
    "Language": "Язык",
}

VALUE_RU = {
    "Female": "Женский",
    "Male": "Мужской",
    "Active": "Активен",
    "Disbanded": "Расформирован",
    "Unknown": "Неизвестно",
    "Undisclosed": "Не раскрыто",
    "None": "Нет",
    "Alive": "Жив",
    "Dead": "Мёртв",
    "Deceased": "Погиб",
}

CLASS_RU = {
    "Caster": "Кастер",
    "Guard": "Гвардеец",
    "Sniper": "Снайпер",
    "Defender": "Защитник",
    "Medic": "Медик",
    "Supporter": "Поддержка",
    "Vanguard": "Авангард",
    "Specialist": "Специалист",
}

RACE_RU = {
    "Cautus": "Каутус",
    "Feline": "Фелин",
    "Lupo": "Люпо",
    "Vulpo": "Вульпо",
    "Perro": "Перро",
    "Ursus": "Урсус",
    "Forte": "Форте",
    "Savra": "Савра",
    "Liberi": "Либери",
    "Sankta": "Санкта",
    "Sarkaz": "Сарказ",
    "Aegir": "Эгир",
    "Anura": "Анура",
    "Archosauria": "Архозаврия",
    "Caprinae": "Капринэ",
    "Draco": "Драко",
    "Durin": "Дурин",
    "Elafia": "Элафия",
    "Itra": "Итра",
    "Kuranta": "Куранта",
    "Lung": "Лун",
    "Oni": "Они",
    "Petram": "Петрам",
    "Pilosa": "Пилоза",
    "Pythia": "Питиа",
    "Rebbah": "Реббах",
    "Vouivre": "Вувр",
    "Zalak": "Залак",
    "Chimera": "Химера",
}

SECTION_RU = {
    "[Profile]": "[Профиль]",
    "[Background]": "[Биография]",
    "[Clinical Analysis]": "[Клинический анализ]",
    "[Physical Exam]": "[Физический осмотр]",
    "[Basic Info]": "[Основная информация]",
    "[Organization]": "[Организация]",
    "[Overview]": "[Обзор]",
}

# ──────────────────────────────────────────────────────────────────────────────
# 3. Google Translate (free API, batch via delimiter)
# ──────────────────────────────────────────────────────────────────────────────

DELIMITER = " <|SEP|> "
MAX_CHARS = 4500  # Google free limit ~5000 chars

def google_translate(text: str, sl="en", tl="ru") -> str:
    url = (
        "https://translate.googleapis.com/translate_a/single"
        f"?client=gtx&sl={sl}&tl={tl}&dt=t&q=" + urllib.parse.quote(text)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as res:
                data = json.loads(res.read().decode())
            return "".join(p[0] for p in data[0] if p[0])
        except Exception as e:
            if attempt == 2:
                print(f"  [WARN] translation failed: {e}", file=sys.stderr)
                return text
            time.sleep(2 ** attempt)
    return text


def translate_batch(texts: list[str]) -> list[str]:
    """Translate a list of texts using delimiter batching."""
    if not texts:
        return []

    results = []
    batch = []
    batch_len = 0

    for t in texts:
        if batch and batch_len + len(t) + len(DELIMITER) > MAX_CHARS:
            payload = DELIMITER.join(batch)
            translated = google_translate(payload)
            parts = translated.split("<|SEP|>")
            results.extend(p.strip() for p in parts)
            batch = []
            batch_len = 0
            time.sleep(0.5)

        batch.append(t)
        batch_len += len(t) + len(DELIMITER)

    if batch:
        payload = DELIMITER.join(batch)
        translated = google_translate(payload)
        parts = translated.split("<|SEP|>")
        results.extend(p.strip() for p in parts)

    # Pad or truncate to match input length
    while len(results) < len(texts):
        results.append(texts[len(results)])
    return results[:len(texts)]


# ──────────────────────────────────────────────────────────────────────────────
# 4. Translation of structured fields
# ──────────────────────────────────────────────────────────────────────────────

def translate_race(v: str) -> str:
    """Translate race value, handling compounds like 'Cautus/Chimera'."""
    parts = re.split(r"([/,])", v)
    out = []
    for part in parts:
        stripped = part.strip()
        if stripped in RACE_RU:
            out.append(RACE_RU[stripped])
        elif stripped in ("/", ","):
            out.append(stripped)
        else:
            out.append(stripped)
    return "".join(out)


def translate_field_line(line: str) -> str:
    """Translate a [Key] Value line."""
    m = re.match(r"^\[(.+?)\]\s*(.*)", line)
    if not m:
        return line
    key, val = m.group(1), m.group(2).strip()
    key_ru = FIELD_NAME_RU.get(key, key)

    if not val:
        return f"[{key_ru}]"

    # Translate known values
    if key == "Gender" and val in VALUE_RU:
        return f"[{key_ru}] {VALUE_RU[val]}"
    if key == "Race":
        return f"[{key_ru}] {translate_race(val)}"
    if key in ("Status",) and val in VALUE_RU:
        return f"[{key_ru}] {VALUE_RU[val]}"

    # Values that should stay as-is (dates, heights, code names, names)
    if key in ("Code Name", "Full Name", "Date of Birth", "Height",
               "Cell-Originium Assimilation", "Blood Originium-Crystal Density",
               "Chinese Name", "Name"):
        return f"[{key_ru}] {val}"

    # For other fields, keep the original value (places, affiliations — proper nouns)
    return f"[{key_ru}] {val}"


def translate_section_header(line: str) -> str:
    """Translate section headers like [Profile] → [Профиль]."""
    stripped = line.strip()
    return SECTION_RU.get(stripped, stripped)


# ──────────────────────────────────────────────────────────────────────────────
# 5. Translate a single document body
# ──────────────────────────────────────────────────────────────────────────────

def translate_title_line(line: str) -> str:
    """Translate the first line like 'Operator file: Amiya (Caster, rhodes)'."""
    # Operator file: Name (Class, faction) → Оператор: Name (Class_RU, faction)
    m = re.match(r"(Operator file|Character): (.+?)( \((.+?)\))?$", line)
    if m:
        prefix = "Оператор" if m.group(1) == "Operator file" else "Персонаж"
        name = m.group(2)
        if m.group(3):
            class_part = m.group(4)
            parts = class_part.split(", ")
            parts[0] = CLASS_RU.get(parts[0], parts[0])
            return f"{prefix}: {name} ({', '.join(parts)})"
        return f"{prefix}: {name}"

    m = re.match(r"Lore: (.+)", line)
    if m:
        return f"Лор: {m.group(1)}"

    m = re.match(r"Terra: (.+)", line)
    if m:
        return f"Терра: {m.group(1)}"

    return line


def translate_document(title: str, body: str, kind: str) -> tuple[str, str]:
    """Translate a document, returning (new_title, new_body)."""
    lines = body.split("\n")
    out_lines = []
    profile_lines_to_translate = []
    profile_line_indices = []

    # Track whether we're in a narrative section
    in_narrative = False
    narrative_sections = {"[Profile]", "[Background]", "[Overview]"}

    for i, line in enumerate(lines):
        stripped = line.strip()

        # First line — title line
        if i == 0:
            out_lines.append(translate_title_line(stripped))
            continue

        # Empty lines
        if not stripped:
            out_lines.append("")
            in_narrative = False
            continue

        # Section headers
        if stripped in SECTION_RU:
            out_lines.append(SECTION_RU[stripped])
            in_narrative = stripped in narrative_sections
            continue

        # Section header patterns like [Plot: Episode 01]
        if stripped.startswith("[") and stripped.endswith("]"):
            in_narrative = stripped in narrative_sections
            if stripped.startswith("[Organization"):
                out_lines.append(stripped.replace("[Organization", "[Организация"))
            elif stripped.startswith("[Background"):
                out_lines.append(stripped.replace("[Background", "[Биография"))
            elif stripped.startswith("[Notable members"):
                out_lines.append(stripped.replace("[Notable members", "[Известные члены"))
            elif stripped.startswith("[Plot:"):
                out_lines.append(stripped.replace("[Plot:", "[Сюжет:"))
                in_narrative = True
            else:
                out_lines.append(translate_section_header(stripped))
            continue

        # Field lines like [Key] Value
        if stripped.startswith("[") and "]" in stripped and not stripped.endswith("]"):
            out_lines.append(translate_field_line(stripped))
            in_narrative = False
            continue

        # Bars (■■■)
        if "■" in stripped:
            out_lines.append(line)
            continue

        # Narrative text — collect for batch translation
        if in_narrative and len(stripped) > 20:
            profile_lines_to_translate.append(stripped)
            profile_line_indices.append(len(out_lines))
            out_lines.append(None)  # placeholder
            continue

        # Short lines or other — keep as-is
        out_lines.append(line)

    # Batch translate narrative lines
    if profile_lines_to_translate:
        translated = translate_batch(profile_lines_to_translate)
        for idx, text in zip(profile_line_indices, translated):
            out_lines[idx] = text

    # Build new title
    new_title = translate_title_line(title)
    new_body = "\n".join(l if l is not None else "" for l in out_lines)

    return new_title, new_body


# ──────────────────────────────────────────────────────────────────────────────
# 6. Main: process documents.jsonl
# ──────────────────────────────────────────────────────────────────────────────

TRANSLATE_KINDS = {"operator_file", "character", "faction", "location", "world_tip"}
# Also translate "none" kind if title starts with "Terra:" or "Lore:"
TRANSLATE_TITLE_PREFIX = ("Terra:", "Lore:")


def should_translate(doc: dict) -> bool:
    kind = doc.get("metadata", {}).get("kind", "")
    title = doc.get("title", "")
    if kind in TRANSLATE_KINDS:
        return True
    if title.startswith(TRANSLATE_TITLE_PREFIX):
        return True
    return False


def main():
    src = PROJECT / "data" / "store" / "documents.jsonl"
    dst_dir = PROJECT / "data" / "store_ru"
    dst = dst_dir / "documents.jsonl"

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy aliases.jsonl as-is
    aliases_src = PROJECT / "data" / "store" / "aliases.jsonl"
    aliases_dst = dst_dir / "aliases.jsonl"
    if aliases_src.exists():
        import shutil
        shutil.copy2(aliases_src, aliases_dst)
        print(f"Copied aliases.jsonl ({aliases_dst})")

    total = 0
    translated = 0
    skipped = 0

    with open(src, encoding="utf-8") as f_in, open(dst, "w", encoding="utf-8") as f_out:
        for line_no, line in enumerate(f_in, 1):
            doc = json.loads(line)
            total += 1

            if not should_translate(doc):
                # Keep non-translated docs as-is
                f_out.write(line)
                skipped += 1
                continue

            # Skip Chinese docs (lang != "en")
            if doc.get("lang") != "en":
                f_out.write(line)
                skipped += 1
                continue

            try:
                new_title, new_body = translate_document(
                    doc["title"], doc["body"], doc.get("metadata", {}).get("kind", "")
                )
                doc["title"] = new_title
                doc["body"] = new_body
                doc["lang"] = "ru"
                f_out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                translated += 1

                if translated % 50 == 0:
                    print(f"  ... translated {translated} docs (line {line_no}/{total})")
            except Exception as e:
                print(f"  [ERROR] line {line_no} ({doc.get('title', '?')}): {e}", file=sys.stderr)
                f_out.write(line)  # keep original on error
                skipped += 1

    print(f"\nDone! {translated} translated, {skipped} kept as-is, {total} total → {dst}")


if __name__ == "__main__":
    main()

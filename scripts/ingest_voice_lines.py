#!/usr/bin/env python3
"""
Скрипт объединения и загрузки официальных озвученных реплик операторов (Operator Voice Lines)
из charword_table.json в базу данных RAG (data/store/documents.jsonl).

Охватывает 17 675 реплик всех 421 операторов:
- Назначение ассистентом, приветствия, режим ожидания
- Повседневные разговоры (Talk 1, 2, 3)
- Диалоги доверия (Trust Talk 1, 2, 3)
- Разговоры после элитного повышения (Promotion 1, 2)
- Боевые команды, победы и поражения
"""

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("/home/alex/Проекты/tinyllm/data")
PROJECT_ROOT = Path("/home/alex/Проекты/tinyllm")
CHARWORD_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/charword_table.json"
CHAR_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/character_table.json"
ALIASES_FILE = DATA_DIR / "store/aliases.jsonl"
OUT_JSONL = DATA_DIR / "store/imported_voice_lines.jsonl"


def load_russian_names() -> dict[str, str]:
    ru_map: dict[str, str] = {}
    if not ALIASES_FILE.exists():
        return ru_map
    with open(ALIASES_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                canon = row.get("canonical", "").strip()
                alias = row.get("alias", "").strip()
                kind = row.get("kind", "")
                if kind in ("operator", "character") and canon and alias:
                    if any("\u0400" <= ch <= "\u04ff" for ch in alias):
                        ru_map[canon.strip('"').strip("'")] = alias.strip('"').strip("'")
            except Exception:
                continue
    return ru_map


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\\n", "\n")
    text = re.sub(r"<color=[^>]+>", "", text)
    text = text.replace("</color>", "")
    lines = [line.strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def main() -> None:
    print(f"Loading voice lines from {CHARWORD_FILE}...")
    with open(CHARWORD_FILE, encoding="utf-8") as f:
        cw_data = json.load(f)

    with open(CHAR_FILE, encoding="utf-8") as f:
        char_data = json.load(f)

    ru_names = load_russian_names()
    print(f"Loaded {len(ru_names)} Russian operator name aliases.")

    cwords = cw_data.get("charWords", {})
    by_char = defaultdict(list)

    for word_id, w in cwords.items():
        cid = w.get("charId")
        v_title = w.get("voiceTitle", "")
        v_text = clean_text(w.get("voiceText", ""))
        if not cid or not v_text:
            continue
        by_char[cid].append((word_id, v_title, v_text))

    print(f"Found voice lines for {len(by_char)} operators.")

    docs = []
    for char_id, lines in by_char.items():
        char_info = char_data.get(char_id, {})
        char_name_en = char_info.get("name", char_id).strip()
        char_name_ru = ru_names.get(char_name_en)

        if char_name_ru:
            title = f"Реплики и диалоги оператора: {char_name_en} ({char_name_ru})"
            header_name = f"{char_name_en} ({char_name_ru})"
        else:
            title = f"Реплики и диалоги оператора: {char_name_en}"
            header_name = char_name_en

        body_lines = [
            f"# {title}",
            "",
            f"- **Оператор**: {header_name}",
            f"- **Идентификатор персонажа**: `{char_id}`",
            f"- **Число озвученных реплик**: {len(lines)}",
            "",
            "## Собрание монологов и диалогов",
            "",
        ]

        seen_titles = set()
        for _wid, v_title, v_text in lines:
            # Skip exact duplicate title/text entries
            key = (v_title, v_text)
            if key in seen_titles:
                continue
            seen_titles.add(key)

            body_lines.append(f"### {v_title}")
            body_lines.append(f"> {v_text}")
            body_lines.append("")

        body = "\n".join(body_lines).strip()

        doc = {
            "collection": "arknights",
            "source": "operator_voice",
            "external_id": f"voice:{char_id}",
            "title": title,
            "url": None,
            "canon": True,
            "lang": "en",
            "metadata": {
                "trust": 2,
                "kind": "operator_voicelines",
                "char_id": char_id,
                "char_name_en": char_name_en,
                "char_name_ru": char_name_ru,
                "lines_count": len(seen_titles),
            },
            "body": body,
        }
        docs.append(doc)

    print(f"Prepared {len(docs)} operator voice line documents.")

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Saved to {OUT_JSONL}")

    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(OUT_JSONL)]
    print(f"Running ingest command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    print("=== Done ingesting operator voice lines ===")


if __name__ == "__main__":
    main()

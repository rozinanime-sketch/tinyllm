#!/usr/bin/env python3
"""
Скрипт загрузки каноничных описаний и сюжетов костюмов операторов (Operator Skins Lore)
из skin_table.json в базу данных RAG (data/store/documents.jsonl).

Охватывает 486 костюмов коллекций Bloodline of Combat, EPOQUE, 0011,
Raythean Pioneer/Striker, Coral Coast, Ambience Synesthesia, Test Collection и др.
"""

import json
import re
import subprocess
from pathlib import Path

DATA_DIR = Path("/home/alex/Проекты/tinyllm/data")
PROJECT_ROOT = Path("/home/alex/Проекты/tinyllm")
SKIN_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/skin_table.json"
CHAR_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/character_table.json"
ALIASES_FILE = DATA_DIR / "store/aliases.jsonl"
OUT_JSONL = DATA_DIR / "store/imported_skins_lore.jsonl"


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
    print(f"Loading skins from {SKIN_FILE}...")
    with open(SKIN_FILE, encoding="utf-8") as f:
        skin_data = json.load(f)

    with open(CHAR_FILE, encoding="utf-8") as f:
        char_data = json.load(f)

    ru_names = load_russian_names()
    print(f"Loaded {len(ru_names)} Russian operator name aliases.")

    char_skins = skin_data.get("charSkins", {})
    docs = []

    for skin_id, s in char_skins.items():
        disp = s.get("displaySkin")
        if not disp or not disp.get("skinName"):
            continue

        skin_name = disp.get("skinName", "").strip()
        brand = disp.get("skinGroupName", "").strip()
        usage = clean_text(disp.get("usage", ""))
        desc = clean_text(disp.get("description", ""))
        dialog = clean_text(disp.get("dialog", ""))
        content = clean_text(disp.get("content", ""))

        # Skip crossover collaboration skins from non-Arknights franchises if any
        if brand == "CROSSOVER" or any(brand.startswith(p) for p in ("Monster Hunter", "Rainbow Six", "Delicious in Dungeon", "Sanrio", "Taiko", "Rilakkuma")):
            continue

        char_id = s.get("charId", "")
        char_info = char_data.get(char_id, {})
        char_name_en = char_info.get("name", char_id).strip()
        char_name_ru = ru_names.get(char_name_en)

        if char_name_ru:
            title = f"Костюм оператора: {char_name_en} ({char_name_ru}) — {skin_name}"
            header_name = f"{char_name_en} ({char_name_ru})"
        else:
            title = f"Костюм оператора: {char_name_en} — {skin_name}"
            header_name = char_name_en

        if brand:
            title += f" ({brand})"

        body_lines = [
            f"# {title}",
            "",
            f"- **Оператор**: {header_name}",
            f"- **Бренд / Линейка**: {brand if brand else 'Особая коллекция'}",
            f"- **Название облика**: {skin_name}",
            f"- **Идентификатор**: `{skin_id}`",
            "",
        ]

        if usage or desc:
            body_lines.append("## Назначение и контекст")
            if usage:
                body_lines.append(f"- **Контекст**: {usage}")
            if desc:
                body_lines.append(f"- **Описание**: {desc}")
            body_lines.append("")

        if dialog:
            body_lines.append("## Сюжетная заметка и цитата")
            body_lines.append(f"> {dialog}")
            body_lines.append("")

        if content and content != dialog and content != desc:
            body_lines.append("## Дополнительные сведения")
            body_lines.append(content)
            body_lines.append("")

        body = "\n".join(body_lines).strip()

        doc = {
            "collection": "arknights",
            "source": "operator_skin",
            "external_id": f"skin:{skin_id}",
            "title": title,
            "url": None,
            "canon": True,
            "lang": "en",
            "metadata": {
                "trust": 2,
                "kind": "operator_skin",
                "char_id": char_id,
                "char_name_en": char_name_en,
                "char_name_ru": char_name_ru,
                "skin_id": skin_id,
                "skin_name": skin_name,
                "brand": brand,
            },
            "body": body,
        }
        docs.append(doc)

    print(f"Prepared {len(docs)} canonical operator outfit documents.")

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Saved to {OUT_JSONL}")

    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(OUT_JSONL)]
    print(f"Running ingest command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    print("=== Done ingesting operator outfits ===")


if __name__ == "__main__":
    main()

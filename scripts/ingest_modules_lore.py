#!/usr/bin/env python3
"""
Скрипт загрузки историй модулей операторов (Operator Module Stories)
из uniequip_table.json в базу данных RAG (data/store/documents.jsonl).
"""

import json
from pathlib import Path

DATA_DIR = Path("/home/alex/Проекты/tinyllm/data")
UNIEQUIP_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/uniequip_table.json"
CHAR_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/character_table.json"
ALIASES_FILE = DATA_DIR / "store/aliases.jsonl"
DOCUMENTS_FILE = DATA_DIR / "store/documents.jsonl"


def load_russian_names() -> dict[str, str]:
    """Загружает маппинг английских имен операторов в русские из aliases.jsonl."""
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
                    # Проверяем, что alias на кириллице
                    if any("\u0400" <= ch <= "\u04ff" for ch in alias):
                        clean_alias = alias.strip('"').strip("'")
                        clean_canon = canon.strip('"').strip("'")
                        if clean_canon not in ru_map:
                            ru_map[clean_canon] = clean_alias
            except Exception:
                continue
    return ru_map


def clean_story_text(text: str) -> str:
    """Очищает текст истории от системных тегов форматирования игры."""
    text = text.replace("\\n", "\n")
    # Убираем цветные теги <color=...> и </color>
    import re
    text = re.sub(r"<color=[^>]+>", "", text)
    text = text.replace("</color>", "")
    # Убираем множественные пустые строки
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def main() -> None:
    print(f"Loading uniequip data from {UNIEQUIP_FILE}...")
    with open(UNIEQUIP_FILE, encoding="utf-8") as f:
        equip_data = json.load(f)

    with open(CHAR_FILE, encoding="utf-8") as f:
        char_data = json.load(f)

    ru_names = load_russian_names()
    print(f"Loaded {len(ru_names)} Russian operator name aliases.")

    equip_dict = equip_data.get("equipDict", {})
    new_docs = []

    for equip_id, eq in equip_dict.items():
        desc = eq.get("uniEquipDesc", "")
        type_name_1 = eq.get("typeName1", "")
        type_name_2 = eq.get("typeName2", "")
        equip_name = eq.get("uniEquipName", "").strip()
        char_id = eq.get("charId", "")

        # Пропускаем стандартные бейджи и пустые описания
        if type_name_1 == "ORIGINAL" or "Badge" in equip_name or len(desc) < 400:
            continue

        char_info = char_data.get(char_id, {})
        char_name_en = char_info.get("name", char_id).strip()
        char_name_ru = ru_names.get(char_name_en)

        if char_name_ru:
            title = f"История модуля: {char_name_en} ({char_name_ru}) — {equip_name}"
            header_name = f"{char_name_en} ({char_name_ru})"
        else:
            title = f"История модуля: {char_name_en} — {equip_name}"
            header_name = char_name_en

        cleaned_text = clean_story_text(desc)
        if not cleaned_text:
            continue

        module_type = f"{type_name_1}-{type_name_2}" if type_name_2 else type_name_1

        body = (
            f"# {title}\n\n"
            f"- **Оператор**: {header_name}\n"
            f"- **Тип модуля**: {module_type}\n"
            f"- **Оригинальный идентификатор**: `{equip_id}`\n\n"
            f"## Сюжетная запись модуля\n\n"
            f"{cleaned_text}"
        )

        doc = {
            "collection": "arknights",
            "source": "operator_module",
            "external_id": f"module:{equip_id}",
            "title": title,
            "url": None,
            "canon": True,
            "lang": "en",
            "metadata": {
                "trust": 2,
                "kind": "module_story",
                "char_id": char_id,
                "char_name_en": char_name_en,
                "char_name_ru": char_name_ru,
                "equip_id": equip_id,
                "equip_name": equip_name,
                "module_type": module_type,
            },
            "body": body,
        }
        new_docs.append(doc)

    print(f"Extracted {len(new_docs)} operator module stories.")

    out_file = DATA_DIR / "store/imported_modules_lore.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for d in new_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {len(new_docs)} module stories to {out_file}")

    # Use tl-data ingest-jsonl for proper key-preserving upsert
    import subprocess
    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(out_file)]
    print(f"Running ingest command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=Path("/home/alex/Проекты/tinyllm"), check=True)


if __name__ == "__main__":
    main()


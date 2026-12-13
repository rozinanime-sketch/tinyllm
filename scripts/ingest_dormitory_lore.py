#!/usr/bin/env python3
"""
Скрипт загрузки лора общежитий, мебели и историко-культурной обстановки Терры
из building_data.json в базу данных RAG (data/store/documents.jsonl).
"""

import json
import subprocess
from pathlib import Path

DATA_DIR = Path("/home/alex/Проекты/tinyllm/data")
PROJECT_ROOT = Path("/home/alex/Проекты/tinyllm")
BUILDING_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/building_data.json"
OUT_JSONL = DATA_DIR / "store/imported_dormitory_lore.jsonl"


def main() -> None:
    print(f"Loading building and furniture lore from {BUILDING_FILE}...")
    with open(BUILDING_FILE, encoding="utf-8") as f:
        bdata = json.load(f)

    custom_data = bdata.get("customData", {})
    themes = custom_data.get("themes", {})
    furnitures = custom_data.get("furnitures", {})

    print(f"Found {len(themes)} themes and {len(furnitures)} furniture items.")

    docs = []

    for theme_id, t in themes.items():
        theme_name = t.get("name", theme_id).strip()
        theme_desc = t.get("desc", "").strip()
        furni_ids = t.get("furnitures", [])

        # Collect items with descriptions
        items_desc = []
        seen_names = set()

        for fid in furni_ids:
            item = furnitures.get(fid)
            if not item:
                continue
            name = item.get("name", "").strip()
            desc = item.get("description", "").strip()
            usage = item.get("usage", "").strip()
            if not name or name in seen_names:
                continue
            seen_names.add(name)

            item_line = f"- **{name}**"
            details = []
            if desc and desc != name:
                details.append(desc)
            if usage and usage != desc and "improve the ambience" not in usage.lower():
                details.append(f"*(Назначение: {usage})*")
            if details:
                item_line += f": {' '.join(details)}"
            items_desc.append(item_line)

        title = f"Быт и интерьеры Терры: Набор общежития — {theme_name}"
        ext_id = f"dormitory:{theme_id}"

        body_lines = [
            f"# {title}",
            "",
            f"- **Идентификатор набора**: `{theme_id}`",
            f"- **Число уникальных предметов**: {len(items_desc)}",
            "",
            "## Концепция и историческое окружение",
            theme_desc if theme_desc else "Тематический интерьер жилых помещений и баз Терры.",
            "",
            "## Предметы обстановки и материальная культура",
        ]
        if items_desc:
            body_lines.extend(items_desc)
        else:
            body_lines.append("Информация об отдельных предметах отсутствует.")

        body = "\n".join(body_lines)

        doc = {
            "collection": "arknights",
            "source": "dormitory_lore",
            "external_id": ext_id,
            "title": title,
            "url": None,
            "canon": True,
            "lang": "en",
            "metadata": {
                "trust": 2,
                "kind": "dormitory_theme",
                "theme_id": theme_id,
                "theme_name": theme_name,
                "furniture_count": len(items_desc),
            },
            "body": body,
        }
        docs.append(doc)

    print(f"Generated {len(docs)} dormitory theme documents.")

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Saved to {OUT_JSONL}")

    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(OUT_JSONL)]
    print(f"Running ingest command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    print("=== Done ingesting dormitory lore ===")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Скрипт группировки и загрузки описаний и лора наградных медалей Терры (Medal Lore)
из medal_table.json в базу данных RAG (data/store/documents.jsonl).

Охватывает 1 533 медали:
- Медали всех сюжетных событий (Dossoles Holiday, Il Siracusano, Lone Trail, Under Tides и др.)
- Медали Интегрированных Стратегий (IS2, IS3, IS4, IS5, IS6)
- Медали операций аннигиляции и пограничных рубежей (Dossoles Water Gate, South Prison и др.)
- Медали Кризис-контрактов (Contingency Contract)
- Медали Парадокс-симуляций операторов
"""

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("/home/alex/Проекты/tinyllm/data")
PROJECT_ROOT = Path("/home/alex/Проекты/tinyllm")
MEDAL_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/medal_table.json"
STORY_REVIEW_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/story_review_table.json"
OUT_JSONL = DATA_DIR / "store/imported_medals_lore.jsonl"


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
    print(f"Loading medals from {MEDAL_FILE}...")
    with open(MEDAL_FILE, encoding="utf-8") as f:
        mdata = json.load(f)

    with open(STORY_REVIEW_FILE, encoding="utf-8") as f:
        sdata = json.load(f)

    event_names = {k: v.get("name") for k, v in sdata.items() if isinstance(v, dict) and v.get("name")}

    medals = mdata.get("medalList", [])
    print(f"Found {len(medals)} medals.")

    # Grouping by theme/event/category
    groups = defaultdict(list)

    for m in medals:
        mid = m.get("medalId", "")
        desc = clean_text(m.get("description", ""))
        if not desc:
            continue

        parts = mid.split("_")
        if len(parts) >= 3 and parts[1] == "activity":
            act_id = parts[2]
            name = event_names.get("act" + act_id) or event_names.get(act_id) or f"Событие {act_id}"
            cat_id = f"activity_{act_id}"
            cat_title = f"Медали события: {name}"
            category = "event_medals"
        elif len(parts) >= 3 and parts[1] == "rune":
            cat_id = "contingency_contract"
            cat_title = "Медали Кризис-контрактов (Contingency Contract)"
            category = "crisis_medals"
        elif len(parts) >= 3 and parts[1] == "rogue":
            r_num = parts[2]
            cat_id = f"roguelike_is{r_num}"
            cat_title = f"Медали Интегрированных Стратегий: IS{r_num}"
            category = "rogue_medals"
        elif len(parts) >= 3 and parts[1] in ("tower", "hardtower"):
            cat_id = "sss_towers"
            cat_title = "Медали Башен безопасности SSS (Stationary Security Service)"
            category = "sss_medals"
        elif len(parts) >= 3 and parts[1] == "sandbox":
            cat_id = "reclamation_algorithm"
            cat_title = "Медали Алгоритма выживания (Reclamation Algorithm / Пески Саргона)"
            category = "sandbox_medals"
        elif len(parts) >= 3 and parts[1] == "camp":
            cat_id = "annihilation"
            cat_title = "Медали боевых рубежей Аннигиляции (Annihilation Missions)"
            category = "annihilation_medals"
        elif len(parts) >= 3 and parts[1] == "story":
            # Operator paradox simulation medals
            cat_id = "operator_paradox"
            cat_title = "Медали прохождения личных парадокс-симуляций операторов"
            category = "paradox_medals"
        elif len(parts) >= 3 and parts[1] == "stage":
            cat_id = "main_campaign_stages"
            cat_title = "Медали основных тактических операций кампании"
            category = "stage_medals"
        else:
            cat_id = "general_career"
            cat_title = "Медали карьеры Доктора и развития базы Родос Айленд"
            category = "career_medals"

        groups[(cat_id, cat_title, category)].append(m)

    print(f"Grouped into {len(groups)} thematic medal sets.")

    docs = []
    # If a group has too many medals (e.g. > 35), split it into parts to keep ideal document size
    for (cat_id, cat_title, category), mlist in groups.items():
        chunk_size = 25
        for part_idx in range(0, len(mlist), chunk_size):
            chunk = mlist[part_idx : part_idx + chunk_size]
            part_num = (part_idx // chunk_size) + 1
            total_parts = (len(mlist) + chunk_size - 1) // chunk_size

            doc_title = cat_title
            ext_id = f"medal_set:{cat_id}"
            if total_parts > 1:
                doc_title += f" (Часть {part_num} из {total_parts})"
                ext_id += f"_p{part_num}"

            body_lines = [
                f"# {doc_title}",
                "",
                f"- **Категория**: `{category}`",
                f"- **Количество наград в части**: {len(chunk)}",
                "",
                "## Каталог наград и сюжетные описания",
                "",
            ]

            for m in chunk:
                m_name = m.get("medalName", m.get("medalId"))
                m_method = clean_text(m.get("getMethod", ""))
                m_desc = clean_text(m.get("description", ""))
                rarity = m.get("rarity", "")

                body_lines.append(f"### Медаль: «{m_name}» ({rarity})")
                if m_method:
                    body_lines.append(f"- **Условие получения**: {m_method}")
                if m_desc:
                    body_lines.append(f"- **Сюжетная надпись / Лор**:\n  > {m_desc}")
                body_lines.append("")

            body = "\n".join(body_lines).strip()

            doc = {
                "collection": "arknights",
                "source": "game_medals",
                "external_id": ext_id,
                "title": doc_title,
                "url": None,
                "canon": True,
                "lang": "en",
                "metadata": {
                    "trust": 2,
                    "kind": "medals_collection",
                    "category": category,
                    "cat_id": cat_id,
                    "medals_count": len(chunk),
                },
                "body": body,
            }
            docs.append(doc)

    print(f"Generated {len(docs)} medal lore documents.")

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Saved to {OUT_JSONL}")

    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(OUT_JSONL)]
    print(f"Running ingest command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    print("=== Done ingesting medals lore ===")


if __name__ == "__main__":
    main()

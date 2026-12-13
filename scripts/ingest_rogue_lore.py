#!/usr/bin/env python3
"""
Скрипт загрузки сюжетов и концовок Интегрированных Стратегий (Roguelike IS1-IS5)
из gamedata/story/obt/rogue/ в базу данных RAG (data/store/documents.jsonl).
"""

import json
import re
import subprocess
from pathlib import Path

DATA_DIR = Path("/home/alex/Проекты/tinyllm/data")
PROJECT_ROOT = Path("/home/alex/Проекты/tinyllm")
ROGUE_STORY_DIR = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/story/obt/rogue"
TOPIC_TABLE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/roguelike_topic_table.json"
CHAR_FILE = DATA_DIR / "raw/arknights-gamedata-2026/en/gamedata/excel/character_table.json"
ALIASES_FILE = DATA_DIR / "store/aliases.jsonl"
OUT_JSONL = DATA_DIR / "store/imported_rogue_lore.jsonl"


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


def format_speaker(speaker_id: str, char_data: dict[str, dict], ru_names: dict[str, str]) -> str:
    char_info = char_data.get(speaker_id, {})
    en_name = char_info.get("name", speaker_id)
    ru_name = ru_names.get(en_name)
    if ru_name:
        return f"{ru_name} ({en_name})"
    return en_name


def clean_script_dialog(raw: str, char_data: dict[str, dict], ru_names: dict[str, str]) -> str:
    lines: list[str] = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Skip pure scripting header directives
        if any(line.startswith(prefix) for prefix in ("[Title]", "[Div]", "[Predicate", "[Decision", "[Character", "[Background", "[PlayMusic", "[StopMusic", "[Delay")):
            continue

        # Extract Dialog speaker
        m = re.match(r'^\[Dialog\([^)]*head="([^"]+)"[^)]*\)\](.*)$', line)
        if m:
            speaker_id = m.group(1)
            speaker_str = format_speaker(speaker_id, char_data, ru_names)
            content = m.group(2).strip()
            # Clean inner tags
            content = re.sub(r"\[[^\]]+\]", "", content).strip()
            if content:
                lines.append(f"**{speaker_str}**: {content}")
            continue

        # Strip generic tags
        cleaned = re.sub(r"\[[^\]]+\]", "", line).strip()
        if cleaned:
            lines.append(cleaned)

    result = "\n\n".join(lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def main() -> None:
    print(f"Loading Roguelike story data from {ROGUE_STORY_DIR}...")
    with open(TOPIC_TABLE, encoding="utf-8") as f:
        topic_data = json.load(f)

    with open(CHAR_FILE, encoding="utf-8") as f:
        char_data = json.load(f)

    ru_names = load_russian_names()
    print(f"Loaded {len(ru_names)} Russian operator name aliases.")

    # Topic metadata lookup
    topics = topic_data.get("topics", {})
    details = topic_data.get("details", {})

    all_files = sorted(ROGUE_STORY_DIR.glob("**/*.txt"))
    print(f"Found {len(all_files)} rogue story text files.")

    docs = []

    for file_path in all_files:
        rel_path = file_path.relative_to(ROGUE_STORY_DIR)
        parts = rel_path.parts
        file_stem = file_path.stem

        with open(file_path, encoding="utf-8") as f:
            raw_text = f.read()

        body_text = clean_script_dialog(raw_text, char_data, ru_names)
        if len(body_text) < 100:
            continue

        # Identify topic and category
        topic_code = ""
        topic_name = "Integrated Strategies"
        category = "story"
        sub_title = file_stem

        # IS1: month_chat_rogue_1_X/month_chat_rogue_1_X_Y.txt
        if parts[0].startswith("month_chat_rogue_1_"):
            topic_code = "rogue_1"
            topic_name = topics.get("rogue_1", {}).get("name", "Phantom & Crimson Solitaire")
            # In obt/rogue/ rogue_1 is actually Ceobe's Fungimist / Phantom
            m_squad = re.search(r"month_chat_rogue_1_(\d+)_(\d+)", file_stem)
            if m_squad:
                squad_idx = m_squad.group(1)
                part_idx = m_squad.group(2)
                team_key = f"month_team_{squad_idx}"
                team_info = details.get("rogue_1", {}).get("monthSquad", {}).get(team_key, {})
                team_name = team_info.get("teamName", f"Squad {squad_idx}")
                category = "month_record"
                sub_title = f"Месячная запись: {team_name} (Часть {part_idx})"
        elif parts[0] in ("rogue_2", "rogue_3", "rogue_4", "rogue_5"):
            t_num = parts[0].split("_")[1]
            topic_code = f"rogue_{t_num}"
            topic_name = topics.get(topic_code, {}).get("name", f"Integrated Strategies {t_num}")

            if "endbook" in parts:
                category = "ending"
                m_end = re.search(r"endbook_rogue_\d+_(\d+)_(\d+)", file_stem)
                if m_end:
                    end_idx = m_end.group(1)
                    part_idx = m_end.group(2)
                    ending_key_candidates = [
                        f"ro_ending_{end_idx}",
                        f"ro{t_num}_ending_{end_idx}",
                        f"ending_{end_idx}",
                    ]
                    endings_map = details.get(topic_code, {}).get("endings", {})
                    end_info = {}
                    for k in ending_key_candidates:
                        if k in endings_map:
                            end_info = endings_map[k]
                            break
                    end_name = end_info.get("name", f"Ending {end_idx}")
                    sub_title = f"Концовка: {end_name} (Часть {part_idx})"
                else:
                    sub_title = f"Концовка: {file_stem}"
            elif "monthrecord" in parts:
                category = "month_record"
                m_rec = re.search(r"month_(?:record|chat)_rogue_\d+_(\d+)_(\d+)", file_stem)
                if m_rec:
                    squad_idx = m_rec.group(1)
                    part_idx = m_rec.group(2)
                    team_key = f"month_team_{squad_idx}"
                    team_info = details.get(topic_code, {}).get("monthSquad", {}).get(team_key, {})
                    team_name = team_info.get("teamName", f"Squad {squad_idx}")
                    sub_title = f"Месячная экспедиция: {team_name} (Часть {part_idx})"
                else:
                    sub_title = f"Месячная экспедиция: {file_stem}"
            elif "challenge" in parts:
                category = "expedition_log"
                sub_title = f"Экспедиционный журнал Сами: {file_stem}"

        doc_title = f"Лор Интегрированных Стратегий: {topic_name} — {sub_title}"
        ext_id = f"rogue:{str(rel_path)}"

        full_body = (
            f"# {doc_title}\n\n"
            f"- **Тема**: {topic_name} (`{topic_code}`)\n"
            f"- **Категория**: `{category}`\n"
            f"- **Файл источника**: `{rel_path}`\n\n"
            f"## Содержание\n\n"
            f"{body_text}"
        )

        doc = {
            "collection": "arknights",
            "source": "rogue_story",
            "external_id": ext_id,
            "title": doc_title,
            "url": None,
            "canon": True,
            "lang": "en",
            "metadata": {
                "trust": 2,
                "kind": "rogue_story",
                "topic": topic_code,
                "topic_name": topic_name,
                "category": category,
                "file": str(rel_path),
            },
            "body": full_body,
        }
        docs.append(doc)

    print(f"Prepared {len(docs)} Roguelike lore documents.")

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Saved to {OUT_JSONL}")

    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(OUT_JSONL)]
    print(f"Running ingest command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    print("=== Done ingesting Roguelike lore ===")


if __name__ == "__main__":
    main()

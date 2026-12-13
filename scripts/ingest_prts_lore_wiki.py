#!/usr/bin/env python3
"""
Ингестор глубоких аналитических материалов PRTS Lore Wiki:
1. 1 048 детальных досье оперативников и NPC (data/char_v3 и data/chars)
2. 480 сюжетных разборов актов, ивентов и историй (data/stories)
3. Обогащение словаря псевдонимов (aliases.jsonl)
"""

import glob
import json
import re
import subprocess
from pathlib import Path

ROOT = Path("/home/alex/Проекты/tinyllm")
PRTS_DIR = ROOT / "data/raw/prts-lore-wiki/data"
GAMEDATA_CN = ROOT / "data/raw/arknights-gamedata-2026/cn/gamedata/excel"
GAMEDATA_EN = ROOT / "data/raw/arknights-gamedata-2026/en/gamedata/excel"
STORE_DIR = ROOT / "data/store"
OUT_JSONL = STORE_DIR / "imported_prts_lore_wiki.jsonl"
ALIASES_FILE = STORE_DIR / "aliases.jsonl"


def extract_tag(content: str, tag: str) -> str:
    """Извлекает содержимое тега <tag>...</tag>."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", content, re.DOTALL)
    return m.group(1).strip() if m else ""


def load_gamedata_lookups():
    """Загружает соответствия имен персонажей и событий."""
    char_cn_en = {}
    if (GAMEDATA_CN / "character_table.json").exists():
        with open(GAMEDATA_CN / "character_table.json", encoding="utf-8") as f:
            data = json.load(f)
            for cid, info in data.items():
                appellation = info.get("appellation", "").strip()
                name_cn = info.get("name", "").strip()
                char_cn_en[cid] = {"en": appellation, "cn": name_cn}

    act_cn_en = {}
    if (GAMEDATA_EN / "activity_table.json").exists() and (GAMEDATA_CN / "activity_table.json").exists():
        with open(GAMEDATA_EN / "activity_table.json", encoding="utf-8") as fe, open(
            GAMEDATA_CN / "activity_table.json", encoding="utf-8"
        ) as fcn:
            data_en = json.load(fe).get("basicInfo", {})
            data_cn = json.load(fcn).get("basicInfo", {})
            for aid, info in data_en.items():
                act_cn_en[aid] = {
                    "en": info.get("name", "").strip(),
                    "cn": data_cn.get(aid, {}).get("name", "").strip(),
                }

    # Русские имена из существующих aliases.jsonl
    ru_map = {}
    if ALIASES_FILE.exists():
        with open(ALIASES_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if obj.get("source") == "ru-wiki":
                        ru_map[obj["canonical"].lower()] = obj["alias"]
                        # также по cn
                        ru_map[obj["alias"].lower()] = obj["alias"]
                except Exception:
                    pass

    return char_cn_en, act_cn_en, ru_map


def parse_character_file(filepath: Path, char_cn_en: dict, ru_map: dict):
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    cid = extract_tag(content, "ID") or filepath.stem
    name_cn = extract_tag(content, "名称")
    alt_names = extract_tag(content, "其他名称")
    brief = extract_tag(content, "简要介绍")
    relations = extract_tag(content, "相关角色")
    detail = extract_tag(content, "详细介绍")
    highlights = extract_tag(content, "剧情高光")
    combat = extract_tag(content, "战斗表现")
    trivia = extract_tag(content, "trivia")
    comment = extract_tag(content, "角色点评")

    if not name_cn and not brief and not detail:
        return None, []

    # Разрешение английского и русского имени
    lookup = char_cn_en.get(cid, {})
    name_en = lookup.get("en", "")
    name_ru = ""

    if name_en:
        name_ru = ru_map.get(name_en.lower(), "")
    if not name_ru and name_cn:
        name_ru = ru_map.get(name_cn.lower(), "")

    # Формирование заголовка
    title_parts = []
    if name_ru:
        title_parts.append(name_ru)
    if name_en and name_en != name_ru:
        title_parts.append(name_en)
    if name_cn:
        title_parts.append(f"({name_cn})")

    title_str = " / ".join(p for p in title_parts if not p.startswith("("))
    if name_cn:
        title_str += f" ({name_cn})"
    if not title_str.strip():
        title_str = cid

    title = f"[PRTS Досье] {title_str}"

    # Сбор тела статьи в Markdown
    body_lines = [
        f"# {title_str} — Аналитическое досье PRTS Lore Wiki",
        "",
        f"- **Идентификатор**: `{cid}`",
    ]
    if alt_names:
        body_lines.append(f"- **Альтернативные имена**: {alt_names}")
    if name_ru:
        body_lines.append(f"- **Русское имя**: {name_ru}")
    if name_en:
        body_lines.append(f"- **Кодовое имя (EN)**: {name_en}")
    body_lines.append("")

    if brief:
        body_lines.extend(["## Краткая характеристика и статус", brief, ""])

    if relations:
        body_lines.extend(["## Отношения и связи с персонажами", relations, ""])

    if detail:
        body_lines.extend(["## Подробная биография и хронология жизни", detail, ""])

    if highlights:
        body_lines.extend(["## Ключевые сюжетные кульминации и цитаты", highlights, ""])

    if combat:
        body_lines.extend(["## Боевые способности и применение искусств", combat, ""])

    if trivia:
        body_lines.extend(["## Исторические факты и концептуальные отсылки", trivia, ""])

    if comment:
        body_lines.extend(["## Анализ роли в метасюжете", comment, ""])

    body = "\n".join(body_lines).strip()

    # Сбор алиасов для персонажа
    new_aliases = []
    canonical_name = name_en or name_ru or name_cn
    if canonical_name:
        if name_cn:
            new_aliases.append((name_cn, canonical_name))
        if alt_names:
            for alt in alt_names.replace("；", ";").split(";"):
                alt = alt.strip()
                if alt and len(alt) > 1:
                    new_aliases.append((alt, canonical_name))
        if name_ru and name_ru != canonical_name:
            new_aliases.append((name_ru, canonical_name))

    doc = {
        "collection": "arknights",
        "source": "prts_lore_wiki",
        "external_id": f"prts_char_{cid}",
        "lang": "zh",
        "title": title,
        "body": body,
        "canon": True,
        "trust": 4,
    }
    return doc, new_aliases


def parse_story_file(filepath: Path, act_cn_en: dict, ru_map: dict):
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    sid = extract_tag(content, "ID") or filepath.stem
    act_name = extract_tag(content, "活动名称")
    summary = extract_tag(content, "剧情总结")
    highlights = extract_tag(content, "剧情高光")
    trivia = extract_tag(content, "trivia")
    chars = extract_tag(content, "关键人物")
    char_roles = extract_tag(content, "角色剧情概括")
    factions = extract_tag(content, "关键阵营")

    if not summary and not char_roles and not highlights:
        return None, []

    lookup = act_cn_en.get(sid, {})
    name_en = lookup.get("en", "")
    name_cn = act_name or lookup.get("cn", "")
    name_ru = ""

    if name_en:
        name_ru = ru_map.get(name_en.lower(), "")
    if not name_ru and name_cn:
        name_ru = ru_map.get(name_cn.lower(), "")

    title_parts = []
    if name_ru:
        title_parts.append(name_ru)
    if name_en and name_en != name_ru:
        title_parts.append(name_en)
    if name_cn:
        title_parts.append(f"({name_cn})")

    title_str = " / ".join(p for p in title_parts if not p.startswith("("))
    if name_cn:
        title_str += f" ({name_cn})"
    if not title_str.strip():
        title_str = sid

    title = f"[PRTS Сюжет] {title_str}"

    body_lines = [
        f"# {title_str} — Сюжетный разбор PRTS Lore Wiki",
        "",
        f"- **Событие / ID**: `{sid}`",
    ]
    if factions:
        body_lines.append(f"- **Участвующие фракции**: {factions}")
    if chars:
        body_lines.append(f"- **Ключевые персонажи**: {chars}")
    body_lines.append("")

    if summary:
        body_lines.extend(["## Сюжетная хроника события", summary, ""])

    if highlights:
        body_lines.extend(["## Кульминации и сюжетные цитаты", highlights, ""])

    if trivia:
        body_lines.extend(["## Мироустройство и дополнения к лору Терры", trivia, ""])

    if char_roles:
        body_lines.extend(["## Роли и развитие персонажей в событии", char_roles, ""])

    body = "\n".join(body_lines).strip()

    new_aliases = []
    canonical_name = name_en or name_ru or name_cn
    if canonical_name:
        if name_cn:
            new_aliases.append((name_cn, canonical_name))
        if name_ru and name_ru != canonical_name:
            new_aliases.append((name_ru, canonical_name))

    doc = {
        "collection": "arknights",
        "source": "prts_lore_wiki",
        "external_id": f"prts_story_{sid}",
        "lang": "zh",
        "title": title,
        "body": body,
        "canon": True,
        "trust": 4,
    }
    return doc, new_aliases


def main():
    print("=== Загрузка словарей и соответствий ===", flush=True)
    char_cn_en, act_cn_en, ru_map = load_gamedata_lookups()
    print(f"Справочник персонажей: {len(char_cn_en)} записей", flush=True)
    print(f"Справочник событий: {len(act_cn_en)} записей", flush=True)

    # Собираем файлы персонажей (сначала v3, затем дополняем эксклюзивами v1)
    chars_v3 = [
        Path(p)
        for p in glob.glob(str(PRTS_DIR / "char_v3/*.txt"))
        if not Path(p).name.startswith("prompt_")
    ]
    v3_names = {p.name for p in chars_v3}
    chars_v1_extra = [
        Path(p)
        for p in glob.glob(str(PRTS_DIR / "chars/*.txt"))
        if not Path(p).name.startswith("prompt_") and Path(p).name not in v3_names
    ]

    all_char_files = chars_v3 + chars_v1_extra
    print(f"Файлов персонажей к обработке: {len(all_char_files)} (v3: {len(chars_v3)}, v1 extra: {len(chars_v1_extra)})", flush=True)

    story_files = [Path(p) for p in glob.glob(str(PRTS_DIR / "stories/*.txt"))]
    print(f"Файлов событий к обработке: {len(story_files)}", flush=True)

    documents = []
    collected_aliases = []

    print("\n=== Обработка персонажей ===", flush=True)
    for p in all_char_files:
        doc, aliases = parse_character_file(p, char_cn_en, ru_map)
        if doc:
            documents.append(doc)
            collected_aliases.extend(aliases)

    print(f"Сформировано досье персонажей: {len(documents)}", flush=True)

    print("\n=== Обработка событий и историй ===", flush=True)
    story_count = 0
    for p in story_files:
        doc, aliases = parse_story_file(p, act_cn_en, ru_map)
        if doc:
            documents.append(doc)
            collected_aliases.extend(aliases)
            story_count += 1

    print(f"Сформировано сюжетных разборов: {story_count}", flush=True)
    print(f"Всего документов подготовлено: {len(documents)}", flush=True)

    # Запись во временный JSONL
    print(f"\nСохранение в {OUT_JSONL} ...", flush=True)
    total_chars = 0
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            total_chars += len(doc["body"])
    print(f"Записано {len(documents)} документов ({total_chars:,} символов).", flush=True)

    # Обновление aliases.jsonl
    if collected_aliases:
        print(f"\nОбновление словаря псевдонимов ({len(collected_aliases)} кандидатов)...", flush=True)
        existing_keys = set()
        if ALIASES_FILE.exists():
            with open(ALIASES_FILE, encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        existing_keys.add((obj["alias"].lower(), obj["canonical"].lower()))
                    except Exception:
                        pass

        new_added = 0
        with open(ALIASES_FILE, "a", encoding="utf-8") as f:
            for alias, canon in collected_aliases:
                key = (alias.lower(), canon.lower())
                if key not in existing_keys:
                    entry = {
                        "alias": alias,
                        "canonical": canon,
                        "collection": "arknights",
                        "kind": "character",
                        "source": "prts-wiki",
                        "verified": True,
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    existing_keys.add(key)
                    new_added += 1
        print(f"Добавлено новых уникальных псевдонимов: {new_added}", flush=True)

    # Запуск tl-data ingest-jsonl
    print("\n=== Интеграция в основное хранилище tl-data ===", flush=True)
    res = subprocess.run(
        ["./target/release/tl-data", "ingest-jsonl", str(OUT_JSONL)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print("tl-data output:", res.stdout.strip(), res.stderr.strip(), flush=True)
    if res.returncode != 0:
        print("ОШИБКА tl-data ingest-jsonl!", flush=True)
        return

    # Переиндексация tl-rag
    print("\n=== Переиндексация BM25 поиска tl-rag ===", flush=True)
    res_rag = subprocess.run(
        ["./target/release/tl-rag", "index", "arknights"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print("tl-rag index output:", res_rag.stdout.strip(), flush=True)
    print("\nИнтеграция базы PRTS Lore Wiki успешно завершена!", flush=True)


if __name__ == "__main__":
    main()

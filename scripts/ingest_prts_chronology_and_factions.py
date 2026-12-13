#!/usr/bin/env python3
"""
Ингестор финального пласта PRTS Wiki / Arknights Lore:
1. Хронологическая летопись Терры (时间线.md)
2. Метафизика и законы мира (世界观基线.md)
3. Досье всех 32 фракций и государств (势力档案/)
4. 190 аналитических разборов глав и ивентов (章节摘要/)
5. Хронологический путеводитель (阅读顺序.md)
"""

import glob
import json
import re
import subprocess
from pathlib import Path

ROOT = Path("/home/alex/Проекты/tinyllm")
SRC_DIR = ROOT / "data/raw/arknights-lore-chronology"
STORE_DIR = ROOT / "data/store"
OUT_JSONL = STORE_DIR / "imported_prts_chronology.jsonl"
ALIASES_FILE = STORE_DIR / "aliases.jsonl"

FACTION_RU_MAP = {
    "乌萨斯": "Урсус (Ursus)",
    "企鹅物流": "Penguin Logistics (企鹅物流)",
    "伊比利亚": "Иберия (Iberia)",
    "卡兹戴尔": "Каздель (Kazdel)",
    "卡西米尔": "Казимеж (Kazimierz)",
    "叙拉古": "Сиракузы (Siracusa)",
    "哥伦比亚": "Колумбия (Columbia)",
    "山海众": "Шаньхайчжун (Shanhaizhong)",
    "巴别塔": "Бабель (Babel)",
    "拉特兰": "Латерано (Laterano)",
    "整合运动": "Reunion (整合运动)",
    "梅兰德基金会": "Maylander Foundation (梅兰德基金会)",
    "汐斯塔": "Сиеста (Siesta)",
    "深池": "Дублинн (Dublinn)",
    "深海教会": "Церковь Глубин (Church of the Deep)",
    "炎国": "Янь (Yan)",
    "猩红剧团": "Багрово-алая труппа (Crimson Troupe)",
    "玻利瓦尔": "Боливар (Bolívar)",
    "米诺斯": "Минос (Minos)",
    "维多利亚": "Виктория (Victoria)",
    "罗德岛": "Rhodes Island (罗德岛)",
    "莱塔尼亚": "Лейтания (Leithanien)",
    "莱茵生命": "Rhine Lab (莱茵生命)",
    "萨卡兹军事委员会": "Военная Комиссия Каздели (Kazdel Military Commission)",
    "萨尔贡": "Саргон (Sargon)",
    "蓝卡坞": "Бланкавуд (Blancowood / Bolívar)",
    "谢拉格": "Кьераг (Kjerag)",
    "锈锤": "Ржавые Молоты (Rusthammers)",
    "阿戈尔": "Агор (Aegir)",
    "雷姆必拓": "Рим-Биллитон (Rim Billiton)",
    "黑钢国际": "Blacksteel Worldwide (黑钢国际)",
    "龙门": "Лунмэнь (Lungmen)",
}


def clean_text(text: str) -> str:
    return text.strip()


def main():
    print("=== Начало обработки летописей и фракций PRTS Lore ===", flush=True)
    docs = []

    # 1. Время / Хронология
    timeline_path = SRC_DIR / "时间线.md"
    if timeline_path.exists():
        with open(timeline_path, encoding="utf-8") as f:
            content = f.read()
        docs.append(
            {
                "collection": "arknights",
                "source": "prts_lore_wiki",
                "external_id": "prts_terra_chronology_full",
                "lang": "zh",
                "title": "[PRTS Летопись] Полная хронология и таймлайн Терры (泰拉年表 / 剧情时间线)",
                "body": f"# Полная хронологическая летопись истории Терры (PRTS Wiki / 泰拉年表)\n\n{clean_text(content)}",
                "canon": True,
                "trust": 5,
            }
        )
        print("Обработана полная хронология Терры (时间线.md)", flush=True)

    # 2. Базовые законы и мироустройство
    baseline_path = SRC_DIR / "世界观基线.md"
    if baseline_path.exists():
        with open(baseline_path, encoding="utf-8") as f:
            content = f.read()
        docs.append(
            {
                "collection": "arknights",
                "source": "prts_lore_wiki",
                "external_id": "prts_terra_worldview_baseline",
                "lang": "zh",
                "title": "[PRTS Мироустройство] Базовые законы, Ориджиниум и физика Терры (世界观基线)",
                "body": f"# Базовые законы мироустройства и физики Терры (PRTS Wiki / 世界观基线)\n\n{clean_text(content)}",
                "canon": True,
                "trust": 5,
            }
        )
        print("Обработана база мироустройства Терры (世界观基线.md)", flush=True)

    # 3. Порядок чтения
    reading_order_path = SRC_DIR / "阅读顺序.md"
    if reading_order_path.exists():
        with open(reading_order_path, encoding="utf-8") as f:
            content = f.read()
        docs.append(
            {
                "collection": "arknights",
                "source": "prts_lore_wiki",
                "external_id": "prts_terra_reading_order",
                "lang": "zh",
                "title": "[PRTS Путеводитель] Хронологический порядок чтения сюжета (阅读顺序)",
                "body": f"# Хронологический порядок чтения сюжета Arknights (PRTS Wiki / 阅读顺序)\n\n{clean_text(content)}",
                "canon": True,
                "trust": 5,
            }
        )

    # 4. Фракции и государства (势力档案)
    faction_files = glob.glob(str(SRC_DIR / "势力档案/*.md"))
    faction_count = 0
    for fp in faction_files:
        p = Path(fp)
        if p.name == "README.md":
            continue
        with open(p, encoding="utf-8") as f:
            content = f.read()
        stem = p.stem
        name_ru = FACTION_RU_MAP.get(stem, stem)
        docs.append(
            {
                "collection": "arknights",
                "source": "prts_lore_wiki",
                "external_id": f"prts_faction_{stem}",
                "lang": "zh",
                "title": f"[PRTS Фракция] {name_ru} — Государственное устройство и история",
                "body": f"# {name_ru} — Аналитическое досье фракции PRTS Wiki\n\n{clean_text(content)}",
                "canon": True,
                "trust": 5,
            }
        )
        faction_count += 1
    print(f"Обработано фракций и государств: {faction_count}", flush=True)

    # 5. Сюжетные разборы глав (章节摘要)
    chapter_files = glob.glob(str(SRC_DIR / "章节摘要/*.md"))
    chapter_count = 0
    for fp in chapter_files:
        p = Path(fp)
        with open(p, encoding="utf-8") as f:
            content = f.read()
        stem = p.stem
        clean_title = re.sub(r"^[主线活动干员秘录]+[-·]", "", stem).strip()
        docs.append(
            {
                "collection": "arknights",
                "source": "prts_lore_wiki",
                "external_id": f"prts_chapter_summary_{stem}",
                "lang": "zh",
                "title": f"[PRTS Сюжетное досье] {clean_title} ({stem})",
                "body": f"# Сюжетный аналитический разбор: {clean_title} (PRTS Lore Wiki)\n\n{clean_text(content)}",
                "canon": True,
                "trust": 4,
            }
        )
        chapter_count += 1
    print(f"Обработано сюжетных глав и ивентов: {chapter_count}", flush=True)

    print(f"\nВсего новых документов: {len(docs)}", flush=True)
    total_chars = sum(len(d["body"]) for d in docs)
    print(f"Всего символов: {total_chars:,}", flush=True)

    # Запись в JSONL
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Сохранено в {OUT_JSONL}", flush=True)

    # Интеграция через tl-data ingest-jsonl
    print("\n=== Интеграция в tl-data ===", flush=True)
    res = subprocess.run(
        ["./target/release/tl-data", "ingest-jsonl", str(OUT_JSONL)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print("tl-data output:", res.stdout.strip(), res.stderr.strip(), flush=True)

    # Переиндексация tl-rag
    print("\n=== Переиндексация BM25 в tl-rag ===", flush=True)
    res_rag = subprocess.run(
        ["./target/release/tl-rag", "index", "arknights"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print("tl-rag output:", res_rag.stdout.strip(), flush=True)
    print("\nИнтеграция хронологий и фракций успешно завершена!", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Каталогизация и экспорт ключевых карт, схем и иллюстраций из книги 《大地巡旅》
в каталог data/lore_images/ для отображения в Web UI и RAG-ответах.
"""

import os
import sys
import json
import shutil
import subprocess
from pathlib import Path

PDF_PATH = "/home/alex/Проекты/Arknights大地巡旅.pdf"
TMP_DIR = Path("/tmp/terra_img_dump")
OUT_DIR = Path("data/lore_images")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Ключевые иллюстрированные страницы канона (карты, схемы, чертежи):
KEY_ILLUSTRATIONS = [
    {"page": 1, "id": "terra_book_cover", "title": "Обложка книги «Terra: A Journey»", "category": "book"},
    {"page": 8, "id": "terra_world_map_overview", "title": "Обзорная карта исследованных земель Теры", "category": "map"},
    {"page": 11, "id": "originium_crystal_activation", "title": "Схема фаз активности кристаллов Ориджиниума", "category": "science"},
    {"page": 19, "id": "originium_arts_casting_devices", "title": "Чертежи фокусирующих устройств Originium Arts", "category": "tech"},
    {"page": 24, "id": "catastrophe_formation_pyramid", "title": "Формирование Катастрофы и пирамидальные кристаллы", "category": "catastrophe"},
    {"page": 32, "id": "nomadic_city_structure_blueprint", "title": "Инженерная схема устройства Мобильного города (Nomadic City)", "category": "city"},
    {"page": 45, "id": "rhodes_island_landship_diagram", "title": "Внутренняя компоновка корабля Родос Айленд", "category": "faction"},
    {"page": 78, "id": "victoria_londinium_city_sectors", "title": "Сектора и паровые энергосистемы Лондиниума (Виктория)", "category": "city"},
    {"page": 124, "id": "ursus_cherobog_core_city", "title": "Центральный энергоблок Чернобога (Урсус)", "category": "city"},
    {"page": 168, "id": "yan_lungmen_nomadic_substructures", "title": "Нижние уровни и плавучие доки Лунмэня (Ян)", "category": "city"},
    {"page": 210, "id": "columbia_trimounts_pioneer_bases", "title": "Лаборатории Тримаунтс и пионерские базы (Колумбия)", "category": "city"},
    {"page": 260, "id": "leithanien_originium_spires", "title": "Башни шпилевых заклинателей Лейтании", "category": "city"},
    {"page": 305, "id": "kazimierz_grand_knight_arena", "title": "Арена Рыцарского состязания Казимежа", "category": "city"},
    {"page": 345, "id": "iberia_coastal_lighthouses", "title": "Маяки и остатки Золотого флота Иберии", "category": "city"},
    {"page": 380, "id": "sami_demons_of_the_north_boundary", "title": "Граница вечной мерзлоты Сами и зона Коллапса", "category": "lore"},
    {"page": 448, "id": "erikson_handwritten_letter_kaltsit", "title": "Рукописное письмо доктора Эриксона к Кальцит (1098 год)", "category": "document"},
    {"page": 449, "id": "erikson_handwritten_epilogue", "title": "Заключительные рукописные заметки доктора Эриксона", "category": "document"},
]

def main():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    catalog = []
    
    print(f"Экспорт {len(KEY_ILLUSTRATIONS)} ключевых схем и иллюстраций из книги 《大地巡旅》...")
    for item in KEY_ILLUSTRATIONS:
        p = item["page"]
        img_id = item["id"]
        out_file = OUT_DIR / f"{img_id}.jpg"
        
        # Извлекаем страницу
        prefix = str(TMP_DIR / f"page_{p}")
        subprocess.run(["pdfimages", "-j", "-f", str(p), "-l", str(p), PDF_PATH, prefix], check=True)
        
        # Ищем получившийся jpg
        extracted = list(TMP_DIR.glob(f"page_{p}-*.jpg"))
        if extracted:
            shutil.copy2(extracted[0], out_file)
            size_kb = out_file.stat().st_size // 1024
            print(f"  ✓ Стр. {p:03d} -> {out_file.name} ({size_kb} KB) — {item['title']}")
            catalog.append({
                "page": p,
                "file": out_file.name,
                "url": f"/lore-images/{out_file.name}",
                "title": item["title"],
                "category": item["category"],
            })
            
    # Сохраняем каталог
    index_path = OUT_DIR / "catalog.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
        
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"\nГотово! Каталог сохранен в {index_path}")
    print(f"Всего иллюстраций сохранено: {len(catalog)}")

if __name__ == "__main__":
    main()

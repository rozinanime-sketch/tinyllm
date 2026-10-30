#!/usr/bin/env python3
"""
Сборка генерального трилингвального обучающего корпуса (RU + EN + ZH)
для модели Amiya 1.5B (Config::xxl).

Источники:
1. Arknights CN Store: сюжетные главы 0-14, 5683 истории, досье, модули +
   Книга 《大地巡旅》 (Terra: A Journey) - 448 страниц канона (~42 МБ)
2. Arknights EN Store + Wiki: глобальный сюжет, био персонажей, фракции, локации (~45 МБ)
3. Русский корпус: Tatoeba разговорные диалоги + русские описания и алиасы (~35 МБ)
4. FineWeb-Edu: срез качественных рассуждений и логики (~15 МБ)
"""

import os
import sys
import json
import random
from pathlib import Path

random.seed(42)

STORE_DOCS = Path("data/store/documents.jsonl")
TATOEBA_RU = Path("data/raw/tatoeba/rus_sentences.tsv")
TATOEBA_LINKS = Path("data/raw/tatoeba/rus-eng_links.tsv")
FINEWEB_TXT = Path("data/fineweb-edu.txt")
OUT_CORPUS = Path("data/corpus_trilingual.txt")

def collect_store_documents() -> list[str]:
    print("1. Извлечение документов из data/store/documents.jsonl...")
    docs = []
    if not STORE_DOCS.exists():
        print(f"Ошибка: {STORE_DOCS} не найден!")
        return docs
        
    counts = {"en": 0, "zh": 0, "ru": 0}
    with open(STORE_DOCS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                lang = x.get("lang", "en")
                body = x.get("body", "").strip()
                if body and len(body) > 30:
                    counts[lang] = counts.get(lang, 0) + 1
                    title = x.get("title", "")
                    doc_text = f"# {title}\n\n{body}" if title else body
                    docs.append(doc_text)
            except Exception:
                continue
                
    print(f"   Собрано из store: {len(docs)} документов {counts}")
    return docs

def collect_russian_tatoeba(max_mb: float = 30.0) -> list[str]:
    print("2. Сбор разговорного русского корпуса из Tatoeba...")
    docs = []
    if not TATOEBA_RU.exists():
        print(f"   Предупреждение: {TATOEBA_RU} не найден, пропускаем.")
        return docs
        
    lines_buf = []
    curr_bytes = 0
    max_bytes = int(max_mb * 1024 * 1024)
    
    with open(TATOEBA_RU, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                text = parts[2].strip()
                if len(text) >= 15: # Отсекаем слишком короткие междометия
                    lines_buf.append(text)
                    curr_bytes += len(text.encode("utf-8"))
                    
                    if len(lines_buf) >= 20: # Объединяем в диалоговые блоки
                        docs.append("\n".join(lines_buf))
                        lines_buf = []
                        
                    if curr_bytes >= max_bytes:
                        break
                        
    if lines_buf:
        docs.append("\n".join(lines_buf))
        
    print(f"   Собрано русских блоков: {len(docs)} ({curr_bytes // 1024 // 1024} МБ)")
    return docs

def collect_fineweb_sample(max_mb: float = 15.0) -> list[str]:
    print("3. Сбор среза FineWeb-Edu (логика и рассуждения)...")
    docs = []
    if not FINEWEB_TXT.exists():
        print(f"   Предупреждение: {FINEWEB_TXT} не найден, пропускаем.")
        return docs
        
    curr_bytes = 0
    max_bytes = int(max_mb * 1024 * 1024)
    lines_buf = []
    
    with open(FINEWEB_TXT, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                lines_buf.append(text)
                curr_bytes += len(text.encode("utf-8"))
                
                if len(lines_buf) >= 15:
                    docs.append("\n\n".join(lines_buf))
                    lines_buf = []
                    
                if curr_bytes >= max_bytes:
                    break
                    
    if lines_buf:
        docs.append("\n\n".join(lines_buf))
        
    print(f"   Собрано FineWeb блоков: {len(docs)} ({curr_bytes // 1024 // 1024} МБ)")
    return docs

def main():
    print("=== Генерация сбалансированного трилингвального корпуса ===")
    all_docs = []
    
    # 1. Arknights документы (EN + CN + Terra Lorebook)
    store_docs = collect_store_documents()
    all_docs.extend(store_docs)
    
    # 2. Русский разговорный язык (Tatoeba)
    ru_docs = collect_russian_tatoeba(max_mb=30.0)
    all_docs.extend(ru_docs)
    
    # 3. Английский язык рассуждений (FineWeb)
    fw_docs = collect_fineweb_sample(max_mb=15.0)
    all_docs.extend(fw_docs)
    
    print(f"\nВсего собрано блоков: {len(all_docs)}")
    print("Перемешивание (shuffling) для равномерного распределения языков...")
    random.shuffle(all_docs)
    
    OUT_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    print(f"Запись в {OUT_CORPUS}...")
    
    total_bytes = 0
    with open(OUT_CORPUS, "w", encoding="utf-8") as f:
        for doc in all_docs:
            block = doc.strip() + "\n\n"
            f.write(block)
            total_bytes += len(block.encode("utf-8"))
            
    mb = total_bytes / (1024 * 1024)
    print(f"\nУспех! Итоговый размер корпуса: {mb:.1f} МБ")
    print(f"Файл сохранён: {OUT_CORPUS}")

if __name__ == "__main__":
    main()

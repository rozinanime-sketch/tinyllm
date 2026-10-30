#!/usr/bin/env python3
"""
Скрипт параллельного извлечения и OCR книги «Terra: A Journey» (大地巡旅).
455 страниц официального канонического лора Arknights от Hypergryph.
"""

import os
import sys
import json
import re
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PDF_PATH = "/home/alex/Проекты/Arknights大地巡旅.pdf"
IMG_DIR = Path("/tmp/terra_imgs")
CACHE_DIR = Path("/tmp/terra_ocr_cache")
TESSDATA_DIR = Path("data/tessdata")
OUT_JSONL = Path("data/raw/terra_a_journey_cn.jsonl")
OUT_TXT = Path("data/raw/terra_a_journey_cn.txt")

def clean_ocr_text(raw_text: str) -> tuple[str, str]:
    """
    Очищает распознанный текст от колонтитулов и определяет заголовок секции.
    """
    lines = raw_text.splitlines()
    cleaned_lines = []
    
    header_patterns = [
        re.compile(r'^[=_\-~*\s]*大地[巡过]旅[=_\-~*\s]*$', re.IGNORECASE),
        re.compile(r'^[=_\-~*\s]*TERRA(?::\s*A\s*JOURNEY)?[=_\-~*\s]*$', re.IGNORECASE),
        re.compile(r'^\s*\d{1,3}\s*$'),
        re.compile(r'^[=_\-~*\s]{3,}$'),
        re.compile(r'^s[ao]{2}\s*s?$', re.IGNORECASE),
    ]
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(p.match(stripped) for p in header_patterns):
            continue
        cleaned_lines.append(stripped)
        
    if not cleaned_lines:
        return "", ""
        
    title = ""
    for candidate in cleaned_lines[:3]:
        if len(candidate) <= 30 and not candidate.endswith(('。', '！', '？', '.', '!', '?')):
            title = candidate
            break
            
    body = "\n\n".join(cleaned_lines)
    return title, body

def ocr_single_page(args: tuple[int, Path]) -> dict:
    page_num, img_path = args
    cache_file = CACHE_DIR / f"{page_num:03d}.txt"
    
    if cache_file.exists():
        raw_text = cache_file.read_text(encoding="utf-8")
    else:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OMP_THREAD_LIMIT"] = "1"
        cmd = [
            "tesseract",
            str(img_path),
            "stdout",
            "--tessdata-dir", str(TESSDATA_DIR),
            "-l", "chi_sim+eng",
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, env=env)
            raw_text = proc.stdout
            cache_file.write_text(raw_text, encoding="utf-8")
        except subprocess.CalledProcessError as e:
            raw_text = ""
            
    title, body = clean_ocr_text(raw_text)
    display_title = f"Terra: A Journey (大地巡旅) - {title}" if title else f"Terra: A Journey (大地巡旅) - p.{page_num:03d}"
    
    doc = {
        "collection": "arknights",
        "source": "terra_lorebook",
        "external_id": f"terra_lorebook_p{page_num:03d}",
        "title": display_title,
        "url": None,
        "canon": True,
        "lang": "zh",
        "metadata": {
            "trust": 2, # trust::OFFICIAL
            "page": page_num,
            "book": "Terra: A Journey",
            "section": title,
        },
        "body": body,
    }
    return doc

def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    if not IMG_DIR.exists() or len(list(IMG_DIR.glob("p-*"))) < 400:
        print(f"Извлечение изображений из {PDF_PATH}...", flush=True)
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["pdfimages", "-j", PDF_PATH, str(IMG_DIR / "p")], check=True)
        
    img_files = sorted(list(IMG_DIR.glob("p-*")))
    total_pages = len(img_files)
    print(f"Найдено {total_pages} страниц для OCR распознавания.", flush=True)
    
    tasks = [(idx + 1, f) for idx, f in enumerate(img_files)]
    workers = min(12, os.cpu_count() or 4)
    print(f"Запуск независимого 1-thread-per-process OCR на {workers} параллельных ядрах...", flush=True)
    
    results = {}
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(ocr_single_page, t): t[0] for t in tasks}
        for future in as_completed(futures):
            page_num = futures[future]
            try:
                doc = future.result()
                results[page_num] = doc
            except Exception as e:
                print(f"Ошибка на странице {page_num}: {e}", flush=True)
                
            completed += 1
            if completed % 20 == 0 or completed == total_pages:
                print(f"Прогресс: {completed}/{total_pages} страниц ({completed*100//total_pages}%)", flush=True)
                
    sorted_docs = [results[i] for i in sorted(results.keys()) if results.get(i) and results[i]["body"].strip()]
    
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    
    with open(OUT_JSONL, "w", encoding="utf-8") as f_jsonl:
        for doc in sorted_docs:
            f_jsonl.write(json.dumps(doc, ensure_ascii=False) + "\n")
            
    total_chars = 0
    with open(OUT_TXT, "w", encoding="utf-8") as f_txt:
        for doc in sorted_docs:
            header = f"# {doc['title']}\n\n"
            f_txt.write(header + doc["body"] + "\n\n" + ("=" * 40) + "\n\n")
            total_chars += len(doc["body"])
            
    print(f"\nГотово!", flush=True)
    print(f"Успешно обработано: {len(sorted_docs)} страниц с текстом.", flush=True)
    print(f"Суммарно извлечено: {total_chars:,} символов.", flush=True)
    print(f"Сохранено:", flush=True)
    print(f"  JSONL: {OUT_JSONL}", flush=True)
    print(f"  TXT:   {OUT_TXT}", flush=True)

if __name__ == "__main__":
    main()

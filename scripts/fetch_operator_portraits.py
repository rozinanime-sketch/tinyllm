#!/usr/bin/env python3
"""
Скрипт загрузки официальных аватаров и портретов операторов Arknights
с arknights.wiki.gg для отображения в Web UI и карточках персонажей.
"""

import os
import sys
import json
import urllib.request
import urllib.parse
from pathlib import Path
import time

ALIASES_FILE = Path("data/store/aliases.jsonl")
OUT_DIR = Path("data/avatars")
OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "tinyllm-data/0.1 (personal non-commercial project)"

def get_operators() -> list[str]:
    ops = set()
    if ALIASES_FILE.exists():
        for line in open(ALIASES_FILE, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                if x.get("kind") == "operator" and x.get("canonical"):
                    ops.add(x["canonical"])
            except Exception:
                continue
    fallback = [
        "Amiya", "Kal'tsit", "Ch'en", "SilverAsh", "Texas", "Exusiai", "Surtr", "Eyjafjalla",
        "Nearl", "W", "Lappland", "Thorns", "Saria", "Specter", "Skadi", "Hoshiguma", "Siege",
        "Shining", "Nightingale", "Ifrit", "Mostima", "Hellagur", "Blaze", "Ceobe", "Bagpipe",
        "Phantom", "Rosa", "Suzuran", "Weedy", "Eunectes", "Blemishine", "Mudrock", "Mountain",
        "Archetto", "Dusk", "Saga", "Ash", "Passenger", "Gladiia", "Carnelian", "Pallas",
        "Mizuki", "Saileach", "Fartooth", "Flametail", "Gnosis", "Ling", "Goldenglow", "Fiammetta",
        "Horn", "Specter the Unchained", "Irene", "Ebenholz", "Pozyomka", "Gavial the Invincible",
        "Młynar", "Stainless", "Texas the Omertosa", "Penance", "Chongyue", "Lin", "Qiubai",
        "Ines", "Muelsyse", "Silence the Paradigmatic", "Spuria", "Typhon", "Swire the Elegant Wit",
        "Jessica the Liberated", "Hoederer", "Viviana", "Arturia", "Degenbrecher", "Ray",
        "Shu", "Zuo Le", "Ela", "Ascalon", "Wiś'adel", "Civilight Eterna", "Ulpianus", "Nymph"
    ]
    for fb in fallback:
        ops.add(fb)
    return sorted(list(ops))

def fetch_avatar_batch(batch: list[str]):
    titles = "|".join([f"File:{op} icon.png" for op in batch])
    params = {
        "action": "query",
        "titles": titles,
        "prop": "imageinfo",
        "iiprop": "url",
        "format": "json",
    }
    url = "https://arknights.wiki.gg/api.php?" + urllib.parse.urlencode(params)
    
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  Ошибка запроса API: {e}", flush=True)
        return
        
    pages = data.get("query", {}).get("pages", {})
    for pid, p in pages.items():
        title = p.get("title", "")
        # Имя файла на вики: "File:Amiya icon.png"
        op_name = title.replace("File:", "").replace(" icon.png", "").strip()
        img_info = p.get("imageinfo", [])
        if img_info and op_name:
            img_url = img_info[0].get("url")
            safe_name = op_name.replace("/", "_").replace("\\", "_")
            dest = OUT_DIR / f"{safe_name}.png"
            if dest.exists() and dest.stat().st_size > 1000:
                continue
            try:
                img_req = urllib.request.Request(img_url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(img_req, timeout=15) as r, open(dest, "wb") as f_out:
                    f_out.write(r.read())
                print(f"  ✓ {op_name} ({dest.stat().st_size // 1024} KB)", flush=True)
            except Exception as e:
                print(f"  Ошибка скачивания {op_name}: {e}", flush=True)

def main():
    operators = get_operators()
    print(f"Всего операторов для загрузки аватаров: {len(operators)}", flush=True)
    
    batch_size = 30
    for i in range(0, len(operators), batch_size):
        batch = operators[i:i + batch_size]
        print(f"Загрузка пачки {i+1}–{min(i+batch_size, len(operators))} из {len(operators)}...", flush=True)
        fetch_avatar_batch(batch)
        time.sleep(0.5)
        
    downloaded = len(list(OUT_DIR.glob("*.png")))
    print(f"\nГотово! Всего аватаров в {OUT_DIR}: {downloaded}", flush=True)

if __name__ == "__main__":
    main()

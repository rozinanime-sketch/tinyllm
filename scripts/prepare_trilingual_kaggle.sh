#!/usr/bin/env bash
# Подготовка файлов мультиязычного датасета для Kaggle / Molab
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="data/kaggle-trilingual-ready"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "Копирование файлов для обучения 1.53B модели (Amiya Multilingual)..."

# 1. Мультиязычный BPE токенизатор 8k
cp -v "data/models/arknights-multilingual-8k.bpe" "$OUT_DIR/"

# 2. Трилингвальные бинарные токены (46.2M токенов)
cp -v "data/tokens-trilingual/train.bin" "$OUT_DIR/"
cp -v "data/tokens-trilingual/val.bin" "$OUT_DIR/"

# 3. Книга 《大地巡旅》 (Terra: A Journey)
cp -v "data/raw/terra_a_journey_cn.jsonl" "$OUT_DIR/"

# 4. SFT датасет пар (приоритет sft-v14-ru на русском языке)
if [ -d "data/sft-v14-ru" ]; then
    echo "Копирование русского SFT датасета sft-v14-ru..."
    cp -v "data/sft-v14-ru/train.jsonl" "$OUT_DIR/sft-train.jsonl"
    cp -v "data/sft-v14-ru/eval.jsonl" "$OUT_DIR/sft-eval.jsonl"
    mkdir -p "$OUT_DIR/sft-v14-ru"
    cp -v "data/sft-v14-ru/train.jsonl" "$OUT_DIR/sft-v14-ru/train.jsonl"
    cp -v "data/sft-v14-ru/eval.jsonl" "$OUT_DIR/sft-v14-ru/eval.jsonl"
elif [ -d "data/sft-v13" ]; then
    cp -v "data/sft-v13/train.jsonl" "$OUT_DIR/sft-train.jsonl"
    cp -v "data/sft-v13/eval.jsonl" "$OUT_DIR/sft-eval.jsonl"
fi

echo ""
echo "Готово! Содержимое $OUT_DIR:"
ls -lh "$OUT_DIR"

if command -v kaggle >/dev/null 2>&1 && [ -n "${KAGGLE_USERNAME:-}" ]; then
    printf '{"title": "tinyllm-trilingual", "id": "%s/tinyllm-trilingual", "licenses": [{"name": "other"}]}\n' "$KAGGLE_USERNAME" > "$OUT_DIR/dataset-metadata.json"
    echo "Загрузка обновленного датасета в Kaggle ($KAGGLE_USERNAME/tinyllm-trilingual)..."
    kaggle datasets version -p "$OUT_DIR" -m "1.53B Trilingual: 46.2M tokens (EN+CN+RU + Terra Lorebook) + BPE 8k" -q || \
        kaggle datasets create -p "$OUT_DIR" -q
    echo "Загрузка в Kaggle завершена!"
fi

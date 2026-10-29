#!/usr/bin/env bash
# Подготовка файлов для датасета Kaggle (tinyllm-data) перед запуском в Molab
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="data/kaggle-data-ready"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "Копирование/линковка файлов для обучения 1B модели..."

# 1. Токенизатор 8k BPE (поддержка CJK, RU, EN)
cp -v "data/models/arknights-v3-8k.bpe" "$OUT_DIR/"

# 2. FineWeb-Edu бинарные токены (int_score >= 4)
cp -v "data/tokens-v3-fineweb/train.bin" "$OUT_DIR/tokens-v3-fineweb-train.bin"
cp -v "data/tokens-v3-fineweb/val.bin" "$OUT_DIR/tokens-v3-fineweb-val.bin"

# 3. Полный корпус Arknights лора (10 396 документов, все сюжеты, побочки, модули)
cp -v "data/tokens-v4-full/train.bin" "$OUT_DIR/tokens-v4-full-train.bin"
cp -v "data/tokens-v4-full/val.bin" "$OUT_DIR/tokens-v4-full-val.bin"

# 4. SFT датасет пар с цитированием первоисточников
cp -v "data/sft-v13/train.jsonl" "$OUT_DIR/sft-v13-train.jsonl"
cp -v "data/sft-v13/eval.jsonl" "$OUT_DIR/sft-v13-eval.jsonl"

echo ""
echo "Готово! Содержимое $OUT_DIR:"
ls -lh "$OUT_DIR"

if command -v kaggle >/dev/null 2>&1 && [ -n "${KAGGLE_USERNAME:-}" ]; then
    printf '{"title": "tinyllm-data", "id": "%s/tinyllm-data", "licenses": [{"name": "other"}]}\n' "$KAGGLE_USERNAME" > "$OUT_DIR/dataset-metadata.json"
    echo "Загрузка обновленного датасета в Kaggle ($KAGGLE_USERNAME/tinyllm-data)..."
    kaggle datasets version -p "$OUT_DIR" -m "1B ready: FineWeb-Edu score>=4 + Full Lore + SFT-v13" -q || \
        kaggle datasets create -p "$OUT_DIR" -q
    echo "Загрузка в Kaggle завершена!"
fi

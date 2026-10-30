#!/usr/bin/env bash
# Создание мультиязычного BPE токенизатора v4 (EN + ZH + RU) со словарём 8192 токена.
# Корпус объединяет:
# - Полный английский игровой корпус + биографии и лор с Wiki
# - Полный китайский игровой корпус CN (40 МБ текстов)
# - Русский корпус (пары перевода translate-lore, русские алиасы и вопросы SFT)
# - Срез FineWeb-Edu для общего разговорного лексикона и логики

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-data/models/arknights-multilingual-8k.bpe}
VOCAB_SIZE=${2:-8192}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

log() { echo "$(date +%T) $*"; }

log "Подготовка мультиязычного обучающего корпуса..."

# 1. Извлечение русского текста из translate-lore, aliases и sft
python3 - "$TMP/ru.txt" <<'EOF'
import json, sys, os
out_path = sys.argv[1]
ru_lines = []

# Русские алиасы
if os.path.exists("data/store/aliases.jsonl"):
    for line in open("data/store/aliases.jsonl", encoding="utf-8"):
        x = json.loads(line)
        if x.get("verified") and x.get("alias"):
            ru_lines.append(x["alias"])

# Пары перевода translate-lore.tsv
if os.path.exists("data/translate-lore.tsv"):
    for line in open("data/translate-lore.tsv", encoding="utf-8"):
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            ru_lines.append(parts[0]) # русский вопрос/фраза

# Вопросы и ответы на русском из sft-v13
for sft_dir in ["data/sft-v13", "data/sft-v12", "data/sft-v11"]:
    train_file = os.path.join(sft_dir, "train.jsonl")
    if os.path.exists(train_file):
        for line in open(train_file, encoding="utf-8"):
            x = json.loads(line)
            if x.get("lang") == "ru":
                p = x.get("prompt", "")
                if "<|user|>\n" in p:
                    q = p.split("<|user|>\n", 1)[1].split("\n<|assistant|>")[0]
                    ru_lines.append(q)
                if x.get("answer"):
                    ru_lines.append(x["answer"])
        break

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(ru_lines) + "\n")
print(f"Собрано {len(ru_lines)} русских строк.")
EOF

# 2. Срез FineWeb-Edu для общего разговорного словаря (первые 50 000 строк ~15 МБ)
if [ -f data/fineweb-edu.txt ]; then
    head -n 50000 data/fineweb-edu.txt > "$TMP/fineweb_sample.txt"
else
    touch "$TMP/fineweb_sample.txt"
fi

# 3. Объединение:
# - Английский + китайский корпус игры и Wiki (data/arknights_corpus_multilingual.txt, ~85 МБ)
# - Срез FineWeb-Edu (~15 МБ)
# - Русский корпус с весом x4 для баланса
log "Сборка общего файла для BPE..."
{
    if [ -f data/arknights_corpus_multilingual.txt ]; then
        cat data/arknights_corpus_multilingual.txt
    elif [ -f data/arknights_corpus_full.txt ]; then
        cat data/arknights_corpus_full.txt
        [ -f data/arknights_corpus_cn.txt ] && cat data/arknights_corpus_cn.txt
    fi
    cat "$TMP/fineweb_sample.txt"
    for _ in $(seq 4); do
        cat "$TMP/ru.txt"
    done
} > "$TMP/train_corpus.txt"

CORPUS_SIZE=$(du -h "$TMP/train_corpus.txt" | cut -f1)
log "Общий обучающий корпус собран: $CORPUS_SIZE"

log "Сборка tl-tokenizer..."
cargo build --release -q -p tl-tokenizer

log "Обучение BPE токенизатора на $VOCAB_SIZE токенов..."
./target/release/tl-tokenizer train "$TMP/train_corpus.txt" "$OUT" "$VOCAB_SIZE"

log "Готово! Токенизатор сохранён в $OUT"
./target/release/tl-tokenizer stats "$OUT" "$TMP/train_corpus.txt"

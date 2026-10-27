#!/usr/bin/env bash
# SFT small и medium на sft-v6: пары из поиска с переранжированием, сжатие источников
# сохраняет краткое содержание сцены в вопросах о сцене. Проверка — на 180 вопросах.
# Аргументы — PID, которых надо дождаться. BIN — каталог с бинарниками (по умолчанию target/release).
set -euo pipefail
cd "$(dirname "$0")/.."
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done
test -s data/sft-v6/train.jsonl
BIN=${BIN:-target/release}
TOK=data/models/arknights-ru-4k.bpe
RR=data/models/rerank-v3.tlb

$BIN/tl-train sft --init data/models/small-copy/best.tlm --tokenizer $TOK --data data/sft-v6 \
    --steps 2000 --batch 4 --accum 2 --lr 3e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-small-v6 > data/models/sft-small-v6-train.log 2>&1
$BIN/tl-rag eval data/eval/lore-v2.jsonl --rerank $RR --model data/models/sft-small-v6/best.tlm > data/models/eval180-sft-small-v6.txt 2>&1 &

$BIN/tl-train sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data data/sft-v6 \
    --steps 2000 --batch 4 --accum 2 --lr 1.5e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-medium-v6 > data/models/sft-medium-v6-train.log 2>&1
wait
$BIN/tl-rag eval data/eval/lore-v2.jsonl --rerank $RR --model data/models/sft-medium-v6/best.tlm > data/models/eval180-sft-medium-v6.txt 2>&1

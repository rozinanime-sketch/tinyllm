#!/usr/bin/env bash
# SFT small и medium на парах из поиска с переранжированием (sft-v5) и проверка
# на 180 вопросах с тем же ранжировщиком. Аргументы — PID, которых надо дождаться.
set -euo pipefail
cd "$(dirname "$0")/.."
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done
test -s data/sft-v5/train.jsonl
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train
E=./target/release/tl-rag
RR=data/models/rerank-v3.tlb

$T sft --init data/models/small-copy/best.tlm --tokenizer $TOK --data data/sft-v5 \
    --steps 2000 --batch 4 --accum 2 --lr 3e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-small-v5 > data/models/sft-small-v5-train.log 2>&1
$E eval data/eval/lore-v2.jsonl --rerank $RR --model data/models/sft-small-v5/best.tlm > data/models/eval180-sft-small-v5.txt 2>&1 &

$T sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data data/sft-v5 \
    --steps 2000 --batch 4 --accum 2 --lr 1.5e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-medium-v5 > data/models/sft-medium-v5-train.log 2>&1
wait
$E eval data/eval/lore-v2.jsonl --rerank $RR --model data/models/sft-medium-v5/best.tlm > data/models/eval180-sft-medium-v5.txt 2>&1

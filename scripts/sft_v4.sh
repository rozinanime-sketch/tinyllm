#!/usr/bin/env bash
# SFT small и medium на парах из настоящего поиска (sft-v4) — с теми же настройками, что
# sft-copy и sft-medium на sft-v2, — и проверка на 180 вопросах (data/eval/lore-v2.jsonl).
set -euo pipefail
cd "$(dirname "$0")/.."
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train
E=./target/release/tl-rag

$T sft --init data/models/small-copy/best.tlm --tokenizer $TOK --data data/sft-v4 \
    --steps 2000 --batch 4 --accum 2 --lr 3e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-small-v4 > data/models/sft-small-v4-train.log 2>&1
$E eval data/eval/lore-v2.jsonl --model data/models/sft-small-v4/best.tlm > data/models/eval180-sft-small-v4.txt 2>&1 &

$T sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data data/sft-v4 \
    --steps 2000 --batch 4 --accum 2 --lr 1.5e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-medium-v4 > data/models/sft-medium-v4-train.log 2>&1
wait
$E eval data/eval/lore-v2.jsonl --model data/models/sft-medium-v4/best.tlm > data/models/eval180-sft-medium-v4.txt 2>&1

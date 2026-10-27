#!/usr/bin/env bash
# Предобучение с копирующей головой и подмесью (задача на копирование + QA-пары), затем SFT.
# Параметры как у data/models/small, чтобы val loss можно было сравнить.
set -euo pipefail
cd "$(dirname "$0")/.."
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train

$T train --data data/tokens-ru --tokenizer $TOK --config small --ctx 512 --batch 4 --accum 2 \
    --steps 3000 --lr 6e-4 --warmup 200 --eval-every 250 \
    --copy-head true --copy-rate 0.1 --qa-rate 0.2 --qa-data data/sft-v2 --eval-qa 100 \
    --out data/models/small-copy > data/models/small-copy-train.log 2>&1

$T sft --init data/models/small-copy/best.tlm --tokenizer $TOK --data data/sft-v2 \
    --steps 2000 --batch 4 --accum 2 --lr 3e-4 --eval-qa 100 \
    --out data/models/sft-copy > data/models/sft-copy-train.log 2>&1

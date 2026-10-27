#!/usr/bin/env bash
# medium (27M) на видеокарте: предобучение с копирующей головой и подмесью, затем SFT.
# Данные и подмесь — как в pretrain_copy.sh, чтобы сравнить с small-copy / sft-copy.
set -euo pipefail
cd "$(dirname "$0")/.."
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train

$T train --data data/tokens-ru --tokenizer $TOK --config medium --ctx 512 --batch 4 --accum 2 \
    --steps 4000 --lr 3e-4 --warmup 200 --eval-every 250 \
    --copy-head true --copy-rate 0.1 --qa-rate 0.2 --qa-data data/sft-v2 --eval-qa 100 \
    --gpu true --out data/models/medium-copy > data/models/medium-copy-train.log 2>&1

$T sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data data/sft-v2 \
    --steps 2000 --batch 4 --accum 2 --lr 1.5e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-medium > data/models/sft-medium-train.log 2>&1

#!/usr/bin/env bash
# sft-v7: пары из поиска с поиском сцены по названию (у вопросов о сцене в источниках
# теперь есть краткое содержание, «нет ответа» — только где его правда нет), свой индекс
# вместо Postgres. Потом SFT small и medium (батчи одной длины) и проверка на 180 вопросах
# на видеокарте. Аргументы — PID, которых надо дождаться.
set -euo pipefail
cd "$(dirname "$0")/.."
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train
E=./target/release/tl-rag
RR=data/models/rerank-v3.tlb

$E make-qa data/sft-v7 --retrieved 0.7 --ctx 512 --threads 10 --tokenizer $TOK --rerank $RR > data/sft-v7.log 2>&1
test -s data/sft-v7/train.jsonl

$T sft --init data/models/small-copy/best.tlm --tokenizer $TOK --data data/sft-v7 \
    --steps 2000 --batch 4 --accum 2 --lr 3e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-small-v7 > data/models/sft-small-v7-train.log 2>&1
$E eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model data/models/sft-small-v7/best.tlm > data/models/eval180-sft-small-v7.txt 2>&1

$T sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data data/sft-v7 \
    --steps 2000 --batch 4 --accum 2 --lr 1.5e-4 --eval-qa 100 \
    --gpu true --out data/models/sft-medium-v7 > data/models/sft-medium-v7-train.log 2>&1
$E eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model data/models/sft-medium-v7/best.tlm > data/models/eval180-sft-medium-v7.txt 2>&1

#!/usr/bin/env bash
# Очередь SFT для набора версии V: пары из поиска (если data/sft-V ещё нет), SFT small и medium
# на видеокарте в fp16 и проверка на 180 вопросах.
#   scripts/sft.sh V [PID...]   — PID, которых надо дождаться (например, идущее обучение)
#   NEG=F — доля принудительных отказов в парах из поиска (make-qa --negatives, по умолчанию 0.1)
# Обе модели — батч 8 × 1: при том же эффективном батче быстрее, чем 4 × 2 (small на 15%,
# medium — 2:37 против 3:03 на 200 шагах).
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:?usage: scripts/sft.sh VERSION [PID...]}
shift
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train
E=./target/release/tl-rag
RR=data/models/rerank-v3.tlb
DATA=data/sft-$V

if [ ! -s "$DATA/train.jsonl" ]; then
    $E make-qa "$DATA" --retrieved 0.7 --ctx 512 --threads 10 --tokenizer $TOK --rerank $RR \
        --negatives "${NEG:-0.1}" > "data/sft-$V.log" 2>&1
fi
test -s "$DATA/train.jsonl"

$T sft --init data/models/small-copy/best.tlm --tokenizer $TOK --data "$DATA" \
    --steps 2000 --batch 8 --accum 1 --lr 3e-4 --eval-qa 100 \
    --gpu true --fp16 true --out "data/models/sft-small-$V" > "data/models/sft-small-$V-train.log" 2>&1
$E eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model "data/models/sft-small-$V/best.tlm" \
    > "data/models/eval180-sft-small-$V.txt" 2>&1

$T sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data "$DATA" \
    --steps 2000 --batch 8 --accum 1 --lr 1.5e-4 --eval-qa 100 \
    --gpu true --fp16 true --out "data/models/sft-medium-$V" > "data/models/sft-medium-$V-train.log" 2>&1
$E eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model "data/models/sft-medium-$V/best.tlm" \
    > "data/models/eval180-sft-medium-$V.txt" 2>&1

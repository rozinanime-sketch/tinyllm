#!/usr/bin/env bash
# Долгий SFT medium: V — набор, STEPS — шагов. Проверка на 180 вопросах — best.tlm (по val loss)
# и last.tlm (после последнего шага): при многих проходах по данным они могут различаться.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:?usage: scripts/sft_long.sh VERSION STEPS}
STEPS=${2:?usage: scripts/sft_long.sh VERSION STEPS}
TOK=data/models/arknights-ru-4k.bpe
RR=data/models/rerank-v3.tlb
OUT=data/models/sft-medium-$V-$STEPS
./target/release/tl-train sft --init data/models/medium-copy/best.tlm --tokenizer $TOK --data "data/sft-$V" \
    --steps "$STEPS" --batch 8 --accum 1 --lr 1.5e-4 --eval-qa 100 --eval-every 1000 \
    --gpu true --fp16 true --out "$OUT" > "$OUT-train.log" 2>&1
for m in best last; do
    ./target/release/tl-rag eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model "$OUT/$m.tlm" \
        > "data/models/eval180-sft-medium-$V-$STEPS-$m.txt" 2>&1
done

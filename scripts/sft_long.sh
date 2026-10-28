#!/usr/bin/env bash
# Долгий SFT medium: V — набор, STEPS — шагов. Проверка на 180 вопросах — best.tlm (по val loss)
# и last.tlm (после последнего шага): на 10000 шагах sft-v9 last был лучше (66% против 62%).
# INIT — с какой модели начинать (medium-copy), RR — ранжировщик (rerank-v3). Аргументы после
# STEPS — PID, которых надо дождаться.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:?usage: scripts/sft_long.sh VERSION STEPS}
STEPS=${2:?usage: scripts/sft_long.sh VERSION STEPS}
shift 2
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done
TOK=data/models/arknights-ru-4k.bpe
RR=${RR:-data/models/rerank-v3.tlb}
INIT=${INIT:-data/models/medium-copy/best.tlm}
OUT=data/models/sft-medium-$V-$STEPS
./target/release/tl-train sft --init "$INIT" --tokenizer $TOK --data "data/sft-$V" \
    --steps "$STEPS" --batch 8 --accum 1 --lr 1.5e-4 --eval-qa 100 --eval-every 1000 \
    --gpu true --fp16 true --out "$OUT" > "$OUT-train.log" 2>&1
for m in best last; do
    ./target/release/tl-rag eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model "$OUT/$m.tlm" \
        > "data/models/eval180-sft-medium-$V-$STEPS-$m.txt" 2>&1
done
# для сравнения на тех же данных и поиске — прежняя лучшая модель, если задана
if [ -n "${BASELINE:-}" ]; then
    ./target/release/tl-rag eval data/eval/lore-v2.jsonl --rerank $RR --gpu true --model "$BASELINE" \
        > "data/models/eval180-baseline-for-$V-$STEPS.txt" 2>&1
fi

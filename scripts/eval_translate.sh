#!/usr/bin/env bash
# Сравнение на lore-v3 после обучения переводчика v2: как было (rerank-v5, gate-v5), с карточками
# персонажей в ранжировщике (v6), и с переводчиком. Аргументы — PID, которых надо дождаться.
set -euo pipefail
cd "$(dirname "$0")/.."
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
done
M=data/models/sft-medium-v11-10000/last.tlm
E=./target/release/tl-rag
run() { # имя, ранжировщик, классификатор, переводчик
    TL_GATE=$3 TL_TRANSLATOR=$4 $E eval data/eval/lore-v3.jsonl --gpu true --model $M --rerank $2 \
        > "data/models/eval385-$1.txt" 2>&1
}
TL_TRANSLATOR=data/models/translate-v2/last.tlm $E translate-eval data/translate-v2/eval.jsonl --gpu true \
    > data/models/translate-v2-eval.txt 2>&1
run v11-rr5 data/models/rerank-v5.tlb data/models/gate-v5.tlb off
run v11-rr6 data/models/rerank-v6.tlb data/models/gate-v6.tlb off
run v11-rr6-tr2 data/models/rerank-v6.tlb data/models/gate-v6.tlb data/models/translate-v2/last.tlm
echo done

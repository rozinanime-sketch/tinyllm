#!/usr/bin/env bash
# Проверка на расширенном наборе lore-v3 (385 вопросов): модели по очереди, после PID.
#   scripts/eval_v3.sh "MODEL1 MODEL2 ..." [PID...]
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=${1:?usage: scripts/eval_v3.sh "models..." [PID...]}
shift
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
done
for m in $MODELS; do
    name=$(echo "$m" | sed 's|data/models/||; s|/|-|g; s|\.tlm$||')
    ./target/release/tl-rag eval data/eval/lore-v3.jsonl --gpu true --model "$m" > "data/models/eval385-$name.txt" 2>&1
done

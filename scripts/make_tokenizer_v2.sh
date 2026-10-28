#!/usr/bin/env bash
# Словарь v2: буквы не делятся между токенами (tl-tokenizer, learn_merges), и у русского
# больше места. Русского текста у нас мало (только вопросы и ответы обучающих пар и русские
# имена), поэтому он идёт с весом: корпус игры + русский текст ×10 (около 9% букв).
#
#   scripts/make_tokenizer_v2.sh [пары=data/sft-v11] [выход=data/models/arknights-v2-4k.bpe]
set -euo pipefail
cd "$(dirname "$0")/.."
PAIRS=${1:-data/sft-v11}
OUT=${2:-data/models/arknights-v2-4k.bpe}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

python3 - "$PAIRS/train.jsonl" data/store/aliases.jsonl "$TMP/ru.txt" <<'EOF'
import json, sys
pairs, aliases, out = sys.argv[1:]
ru = []
for line in open(pairs):
    x = json.loads(line)
    if x['lang'] == 'ru':
        q = x['prompt'].split('<|user|>\n', 1)[1].split('\n<|assistant|>')[0]
        ru.append(q + '\n' + x['answer'])
ru += [a['alias'] for a in map(json.loads, open(aliases)) if a['verified']]
open(out, 'w').write('\n'.join(ru) + '\n')
EOF
{ cat data/arknights_corpus_2026.txt; for _ in $(seq 10); do cat "$TMP/ru.txt"; done; } > "$TMP/train.txt"
cargo build --release -q -p tl-tokenizer
./target/release/tl-tokenizer train "$TMP/train.txt" "$OUT" 4096

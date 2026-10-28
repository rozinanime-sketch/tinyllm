#!/usr/bin/env bash
# Переход на свежую выгрузку игры (data/store-2026): хранилище, русские названия, ранжировщик,
# пары sft-v11 (с «кто такой», модулями и врагами), новый корпус и дообучение medium-copy на нём,
# классификатор «есть ли ответ». Аргументы — PID, которых надо дождаться. SFT — отдельно.
set -euo pipefail
cd "$(dirname "$0")/.."
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done
TOK=data/models/arknights-ru-4k.bpe
T=./target/release/tl-train
E=./target/release/tl-rag
D=./target/release/tl-data
log() { echo "$(date +%T) $*"; }

if [ -d data/store-2026 ]; then
    log "store: data/store -> data/store-2025, data/store-2026 -> data/store"
    mv data/store data/store-2025
    mv data/store-2026 data/store
fi
log "russian names from the wiki"
$D aliases > data/aliases-2026.log 2>&1
log "reranker"
$E train-rerank data/models/rerank-v4.tlb > data/models/rerank-v4.log 2>&1
cp data/models/rerank-v4.tlb data/models/rerank.tlb
RR=data/models/rerank-v4.tlb
log "pairs sft-v11"
$E make-qa data/sft-v11 --retrieved 0.7 --ctx 512 --threads 10 --tokenizer $TOK --rerank $RR --negatives 0 \
    > data/sft-v11.log 2>&1
log "corpus"
$D export arknights data/arknights_corpus_2026.txt > data/corpus-2026.log 2>&1
$T prepare data/arknights_corpus_2026.txt $TOK data/tokens-2026 >> data/corpus-2026.log 2>&1
log "pretraining medium-copy on the new corpus"
$T train --data data/tokens-2026 --tokenizer $TOK --init data/models/medium-copy/best.tlm --batch 8 --accum 1 \
    --steps 3000 --lr 2e-4 --warmup 100 --eval-every 500 --copy-rate 0.1 --qa-rate 0.2 --qa-data data/sft-v11 --eval-qa 100 \
    --gpu true --fp16 true --out data/models/medium-copy-2026 > data/models/medium-copy-2026-train.log 2>&1
log "answer gate"
$E train-gate > data/models/gate-2026.log 2>&1
log "done"

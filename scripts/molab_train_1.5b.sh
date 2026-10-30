#!/usr/bin/env bash
# Обучение 1.53B модели-собеседника (Amiya Multilingual) в Molab на NVIDIA RTX GPU:
# Архитектура: Config::xxl (1.53B параметров, ctx 2048, d_model 2048, 28 слоёв, 16 голов, 2 KV-головы GQA 8:1, d_ff 7168)
# Данные: Мультиязычный трилингвальный корпус 46.2M токенов (Arknights CN + EN + Terra Lorebook + Tatoeba RU + FineWeb-Edu)
#
# Запуск:
#   KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train_1.5b.sh
#

set -euo pipefail
cd "$(dirname "$0")/.."

: "${KAGGLE_USERNAME:?нужен KAGGLE_USERNAME}"
: "${KAGGLE_KEY:?нужен KAGGLE_KEY (или токен KGAT_…)}"

case "$KAGGLE_KEY" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY" ;; esac
export DATA=${DATA:-/root/data}
OUT_ROOT=${OUT_ROOT:-/root/out}
mkdir -p "$DATA" "$OUT_ROOT"

log() { echo "$(date +%T) $*"; }

log "================================================================="
log "Запуск обучения 1.53B модели tinyllm (Config::xxl) на GPU"
log "================================================================="

if [ -z "${NVCC:-}" ]; then
    for n in $(find / -path /proc -prune -o -name nvcc -type f -print 2>/dev/null); do
        [ -x "$(dirname "$n")/../nvvm/bin/cicc" ] && { NVCC=$n; break; }
    done
fi
[ -n "${NVCC:-}" ] || { echo "ошибка: не найден nvcc с cicc"; exit 1; }
export NVCC

INC=""
for h in $(find / -path /proc -prune -o \( -name cuda_runtime.h -path '*nvidia/cu13/*' -o -path '*nvidia/cu13/include/cccl/nv/target' \) -print 2>/dev/null); do
    d=$(dirname "$h"); [ "$(basename "$d")" = nv ] && d=$(dirname "$d"); INC="$INC -I$d"
done
export NVCC_PREPEND_FLAGS="$INC"
log "nvcc: $NVCC ($("$NVCC" --version | tail -1))"

command -v kaggle >/dev/null || python3 -m pip install -q --no-cache-dir kaggle 2>&1 | grep -iv "notice\|warning" || true
if [ ! -f "$DATA/arknights-multilingual-8k.bpe" ] || ([ ! -f "$DATA/train.bin" ] && [ ! -f "$DATA/tokens-trilingual/train.bin" ]); then
    log "Загрузка мультиязычного датасета $KAGGLE_USERNAME/tinyllm-trilingual..."
    kaggle datasets download -d "$KAGGLE_USERNAME/tinyllm-trilingual" -p "$DATA" --unzip -q
fi

TOKENIZER="$DATA/arknights-multilingual-8k.bpe"
if [ -f "$DATA/train.bin" ]; then
    TOKENS_DIR="$DATA"
else
    TOKENS_DIR="$DATA/tokens-trilingual"
fi

log "Сборка релиза tl-train..."
cargo build --release -p tl-train

log "== [ЭТАП 1] Претрейнинг 1.53B модели на трилингвальном корпусе..."
./target/release/tl-train train \
    --config xxl \
    --tokenizer "$TOKENIZER" \
    --data "$TOKENS_DIR" \
    --gpu true \
    --ctx 2048 \
    --batch 4 \
    --accum 8 \
    --steps 3000 \
    --lr 3e-4 \
    --warmup 200 \
    --eval-every 250 \
    --out "$OUT_ROOT/pretrain-xxl"

PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/model.tlm"

log "== [ЭТАП 2] Квантование модели (Q4_0)..."
./target/release/tl-train quantize-q4 "$PRETRAIN_WEIGHTS" "$OUT_ROOT/amiya-1.5b-q4.tlm"

log "== [ЭТАП 3] Конвертация в SafeTensors..."
cargo run --release -p tl-convert -- tlm-to-safetensors "$PRETRAIN_WEIGHTS" "$OUT_ROOT/amiya-1.5b.safetensors"

log "================================================================="
log "Обучение и упаковка 1.53B модели завершены успешно!"
ls -lh "$OUT_ROOT"
log "================================================================="

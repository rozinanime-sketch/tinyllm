#!/usr/bin/env bash
# Обучение 1B модели-собеседника в Molab (molab.marimo.io, NVIDIA RTX PRO 6000 Blackwell sm_120):
# Архитектура: Config::xl (1.03B параметров, ctx 1024, d_model 2048, 20 слоёв, 16 голов, d_ff 5504)
# Данные: FineWeb-Edu (int_score >= 4) + Полный корпус Arknights (все побочки и диалоги) + SFT
#
# Запуск:
#   KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train_1b.sh
#   STAGES="lore sft" KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train_1b.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

: "${KAGGLE_USERNAME:?нужен KAGGLE_USERNAME}"
: "${KAGGLE_KEY:?нужен KAGGLE_KEY (или токен KGAT_…)}"

case "$KAGGLE_KEY" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY" ;; esac
STAGES=${STAGES:-fw lore sft quantize quantize-q4}
SFT=${SFT:-sft-v13}
TRANSLATE=${TRANSLATE:-translate-v4}
export DATA=${DATA:-/root/data}
OUT_ROOT=${OUT_ROOT:-/root/out}
mkdir -p "$DATA" "$OUT_ROOT"

log() { echo "$(date +%T) $*"; }

log "=========================================================="
log "Запуск обучения 1B модели tinyllm (Config::xl) на GPU sm_120"
log "=========================================================="

# Поиск рабочего nvcc с cicc (NVIDIA CUDA toolkit)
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

# Скачивание датасета с Kaggle
command -v kaggle >/dev/null || python3 -m pip install -q --no-cache-dir kaggle 2>&1 | grep -iv "notice\|warning" || true
if [ ! -f "$DATA/arknights-v3-8k.bpe" ] || [ ! -f "$DATA/$SFT-train.jsonl" ]; then
    log "Загрузка датасета $KAGGLE_USERNAME/tinyllm-data..."
    kaggle datasets download -d "$KAGGLE_USERNAME/tinyllm-data" -p "$DATA" --unzip -q
fi
ls -lh "$DATA" | sed 's/^/  /'

train() {
    local name=$1 mode=$2; shift 2
    log "== [ЭТАП] $name"
    OUT="$OUT_ROOT/$name" bash scripts/kaggle_train.sh "$mode" "$@"
}

TOKENIZER="arknights-v3-8k.bpe"

for s in $STAGES; do
    case $s in
        fw)
            log "Претрейн 1B на FineWeb-Edu (int_score >= 4, 1.03B параметров, ctx 1024)..."
            TOKENIZER="$TOKENIZER" train 1b-fw train \
                --config xl --ctx 1024 --data tokens-v3-fineweb \
                --steps 20000 --batch 4 --accum 2 --lr 3e-4 --warmup 1000 \
                --eval-every 1000 --fp16 true
            ;;
        lore)
            log "Дообучение 1B на полном корпусе лора Arknights (сюжеты, побочки, модули, диалоги)..."
            TOKENIZER="$TOKENIZER" train 1b-lore train \
                --init "$OUT_ROOT/1b-fw/best.tlm" --data tokens-v4-full \
                --steps 6000 --batch 4 --accum 2 --lr 1.8e-4 --warmup 200 \
                --eval-every 500 --copy-rate 0.1 --qa-rate 0.2 --qa-data "$SFT" \
                --eval-qa 100 --fp16 true
            ;;
        sft)
            log "SFT обучение 1B ответам с цитированием первоисточников..."
            TOKENIZER="$TOKENIZER" train 1b-sft sft \
                --init "$OUT_ROOT/1b-lore/best.tlm" --data "$SFT" \
                --steps 8000 --batch 4 --accum 2 --lr 1.2e-4 \
                --eval-qa 100 --eval-every 500 --fp16 true
            ;;
        quantize)
            log "Квантование чекпоинта 1B в INT8 Q8_0 (4.1 ГБ -> 1.15 ГБ)..."
            if [ -f "$OUT_ROOT/1b-sft/best.tlm" ]; then
                cargo run --release -p tl-train -- quantize \
                    "$OUT_ROOT/1b-sft/best.tlm" "$OUT_ROOT/1b-sft/best-q8.tlm"
                log "Квантование успешно завершено: $(ls -lh "$OUT_ROOT/1b-sft/best-q8.tlm")"
            fi
            ;;
        quantize-q4)
            log "Квантование чекпоинта 1B в 4-бит Q4_0 (4.1 ГБ -> ~640 МБ)..."
            if [ -f "$OUT_ROOT/1b-sft/best.tlm" ]; then
                cargo run --release -p tl-train -- quantize-q4 \
                    "$OUT_ROOT/1b-sft/best.tlm" "$OUT_ROOT/1b-sft/best-q4.tlm"
                log "Квантование Q4_0 успешно завершено: $(ls -lh "$OUT_ROOT/1b-sft/best-q4.tlm")"
            fi
            ;;
        *)
            echo "Неизвестный этап: $s"; exit 1
            ;;
    esac
done

# Выгрузка результатов в Kaggle dataset
UP=/root/upload
rm -rf "$UP"; mkdir -p "$UP"
for d in "$OUT_ROOT"/*/; do
    n=$(basename "$d")
    [ -f "$d/best.tlm" ] && ln -f "$d/best.tlm" "$UP/$n-best.tlm"
    [ -f "$d/best-q8.tlm" ] && ln -f "$d/best-q8.tlm" "$UP/$n-best-q8.tlm"
    [ -f "$d/best-q4.tlm" ] && ln -f "$d/best-q4.tlm" "$UP/$n-best-q4.tlm"
    [ -f "$d/train.log" ] && cp "$d/train.log" "$UP/$n-train.log"
done
printf '{"title": "tinyllm-1b-out", "id": "%s/tinyllm-1b-out", "licenses": [{"name": "other"}]}\n' "$KAGGLE_USERNAME" > "$UP/dataset-metadata.json"
log "Загрузка результатов в $KAGGLE_USERNAME/tinyllm-1b-out..."
if kaggle datasets status "$KAGGLE_USERNAME/tinyllm-1b-out" >/dev/null 2>&1; then
    kaggle datasets version -p "$UP" -m "molab 1B $(date +%F_%H%M) $STAGES" -q
else
    kaggle datasets create -p "$UP" -q
fi
log "Готово! Содержимое: $(ls -lh "$UP" | grep -v metadata | tr '\n' ' ')"

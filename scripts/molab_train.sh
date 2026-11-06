#!/usr/bin/env bash
# Обучение в molab (molab.marimo.io, RTX Pro 6000): данные — из приватного датасета Kaggle,
# результат — в приватный датасет Kaggle <user>/tinyllm-out. Ноутбук molab открыт всем, у кого
# есть ссылка, поэтому в нём ни данных, ни ключей: ключ Kaggle — в переменных окружения из
# скрытого поля, лор в вывод не печатается (только шаги, loss и проценты).
#
#   KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train.sh            # вся цепочка
#   KAGGLE_USERNAME=… KAGGLE_KEY=… STAGES="translate sft" bash scripts/molab_train.sh
#
# Этапы (STAGES, по умолчанию все): fw — язык на FineWeb-Edu, lore — корпус игры, sft — вопросы
# и ответы, translate — переводчик RU/ZH -> EN. Журнал — $OUT/molab.log.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE_USERNAME=${KAGGLE_USERNAME:-arksok}
KAGGLE_KEY=${KAGGLE_KEY:-KGAT_e085ef9f0ae6d6e0c4a2191597e5e87a}
# новые токены Kaggle (KGAT_…) — в KAGGLE_API_TOKEN, старые ключи — в KAGGLE_KEY
case "$KAGGLE_KEY" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY" ;; esac
STAGES=${STAGES:-fw lore sft translate}
SFT=${SFT:-sft-v14}
TRANSLATE=${TRANSLATE:-translate-v4}
export DATA=${DATA:-/root/data}
OUT_ROOT=${OUT_ROOT:-/root/out}
mkdir -p "$DATA" "$OUT_ROOT"
log() { echo "$(date +%T) $*"; }

# nvcc из pip-пакетов NVIDIA: в molab их два набора, и у одного нет cicc — берём тот, где есть;
# заголовки CCCL (nv/target) лежат отдельно, в include/cccl
if [ -z "${NVCC:-}" ]; then
    for n in $(find / -path /proc -prune -o -name nvcc -type f -print 2>/dev/null); do
        [ -x "$(dirname "$n")/../nvvm/bin/cicc" ] && { NVCC=$n; break; }
    done
fi
[ -n "${NVCC:-}" ] || { echo "нет nvcc с cicc"; exit 1; }
export NVCC
INC=""
for h in $(find / -path /proc -prune -o \( -name cuda_runtime.h -path '*nvidia/cu13/*' -o -path '*nvidia/cu13/include/cccl/nv/target' \) -print 2>/dev/null); do
    d=$(dirname "$h"); [ "$(basename "$d")" = nv ] && d=$(dirname "$d"); INC="$INC -I$d"
done
export NVCC_PREPEND_FLAGS="$INC"
log "nvcc: $NVCC ($("$NVCC" --version | tail -1))"

# данные: приватный датасет Kaggle <user>/tinyllm-data
command -v kaggle >/dev/null || python3 -m pip install -q --no-cache-dir kaggle 2>&1 | grep -iv "notice\|warning" || true
if [ ! -f "$DATA/arknights-v3-8k.bpe" ] || [ ! -f "$DATA/$SFT-train.jsonl" ]; then
    log "download $KAGGLE_USERNAME/tinyllm-data"
    kaggle datasets download -d "$KAGGLE_USERNAME/tinyllm-data" -p "$DATA" --unzip -q
fi
ls "$DATA" | sed 's/^/  /'

train() {  # имя этапа, режим tl-train, флаги
    local name=$1 mode=$2; shift 2
    log "== $name"
    OUT="$OUT_ROOT/$name" bash scripts/kaggle_train.sh "$mode" "$@"
}
for s in $STAGES; do
    case $s in
        fw) TOKENIZER=arknights-v3-8k.bpe train base-fw train --config base --ctx 512 --data tokens-v3-fineweb \
                --steps 28000 --batch 8 --accum 1 --lr 3e-4 --warmup 1000 --eval-every 2000 --fp16 true ;;
        lore) TOKENIZER=arknights-v3-8k.bpe train base-lore train --init "$OUT_ROOT/base-fw/best.tlm" --data tokens-v3-lore \
                --steps 6000 --batch 8 --accum 1 --lr 2e-4 --warmup 200 --eval-every 1000 --copy-rate 0.1 \
                --qa-rate 0.2 --qa-data "$SFT" --eval-qa 100 --fp16 true ;;
        sft) TOKENIZER=arknights-v3-8k.bpe train base-sft sft --init "$OUT_ROOT/base-lore/best.tlm" --data "$SFT" \
                --steps 10000 --batch 8 --accum 1 --lr 1.5e-4 --eval-qa 100 --eval-every 1000 --fp16 true ;;
        translate) train translate sft --init medium-copy-2026.tlm --data "$TRANSLATE" \
                --steps 24000 --batch 16 --lr 3e-4 --eval-qa 0 --eval-every 3000 --fp16 true ;;
        *) echo "неизвестный этап $s"; exit 1 ;;
    esac
done

# результат — в приватный датасет <user>/tinyllm-out (новая версия, если он уже есть)
UP=/root/upload
rm -rf "$UP"; mkdir -p "$UP"
for d in "$OUT_ROOT"/*/; do
    n=$(basename "$d")
    [ -f "$d/best.tlm" ] && ln -f "$d/best.tlm" "$UP/$n-best.tlm"
    [ -f "$d/train.log" ] && cp "$d/train.log" "$UP/$n-train.log"
done
printf '{"title": "tinyllm-out", "id": "%s/tinyllm-out", "licenses": [{"name": "other"}]}\n' "$KAGGLE_USERNAME" > "$UP/dataset-metadata.json"
log "upload to $KAGGLE_USERNAME/tinyllm-out (private)"
if kaggle datasets status "$KAGGLE_USERNAME/tinyllm-out" >/dev/null 2>&1; then
    kaggle datasets version -p "$UP" -m "molab $(date +%F_%H%M) $STAGES" -q
else
    kaggle datasets create -p "$UP" -q   # без --public: датасет приватный
fi
log "done: $(ls "$UP" | grep -v metadata | tr '\n' ' ')"

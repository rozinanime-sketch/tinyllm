#!/usr/bin/env bash
# Обучение 1.53B модели-собеседника (Amiya Multilingual) в Molab на NVIDIA RTX GPU:
# Архитектура: Config::xxl (1.53B параметров, ctx 2048, d_model 2048, 28 слоёв, 16 голов, 2 KV-головы GQA 8:1, d_ff 7168)
# Данные: Мультиязычный трилингвальный корпус 46.2M токенов (Arknights CN + EN + Terra Lorebook + Tatoeba RU + FineWeb-Edu)
#
# Запуск:
#   KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train_1.5b.sh

set -euo pipefail
cd "$(dirname "$0")/.."

log() { echo "$(date +%T) $*"; }

log "================================================================="
log "Запуск обучения 1.53B модели tinyllm (Config::xxl) на GPU"
log "================================================================="

# Настройка путей
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"

: "${KAGGLE_USERNAME:?нужен KAGGLE_USERNAME}"
: "${KAGGLE_KEY:?нужен KAGGLE_KEY (или токен KGAT_…)}"

case "$KAGGLE_KEY" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY" ;; esac
export DATA=${DATA:-/root/data}
OUT_ROOT=${OUT_ROOT:-/root/out}
mkdir -p "$DATA" "$OUT_ROOT"

# 1. Проверка системных пакетов glslc / Vulkan (для сборки шейдеров tl-gpu)
if ! command -v glslc >/dev/null || ! [ -e /usr/include/vulkan/vulkan.h ]; then
    log "Установка системных пакетов (glslc, shaderc, libvulkan-dev)..."
    SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
    $SUDO apt-get -qq update >/dev/null 2>&1 || true
    $SUDO apt-get -qq install -y libvulkan1 libvulkan-dev glslc >/dev/null 2>&1 || \
    $SUDO apt-get -qq install -y shaderc >/dev/null 2>&1 || true
fi

# 2. Проверка и установка Rust toolchain (cargo)
if ! command -v cargo >/dev/null; then
    log "Rust/cargo не найден. Установка минимального Rust toolchain..."
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable >/dev/null 2>&1 || \
    curl -sSf https://sh.rustup.rs | sh -s -- -y >/dev/null 2>&1
    [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
    export PATH="$HOME/.cargo/bin:$PATH"
fi
[ -n "$(command -v cargo)" ] || { echo "ошибка: cargo не найден в PATH ($PATH)"; exit 1; }
log "cargo: $(cargo --version)"

# 3. Поиск рабочего nvcc с cicc (NVIDIA CUDA toolkit)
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

# 4. Проверка kaggle CLI
if ! command -v kaggle >/dev/null; then
    log "Установка kaggle CLI..."
    python3 -m pip install -q --no-cache-dir kaggle 2>&1 | grep -iv "notice\|warning" || true
    export PATH="$HOME/.local/bin:$PATH"
fi

# 5. Скачивание датасета с Kaggle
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

export TL_GPU_BACKEND=${TL_GPU_BACKEND:-cuda}

log "Сборка релиза tl-train (backend $TL_GPU_BACKEND)..."
cargo build --release -p tl-train

BATCH=${BATCH:-1}
ACCUM=${ACCUM:-32}
CTX=${CTX:-1024}

if [ -f "$OUT_ROOT/pretrain-xxl/best.tlm" ]; then
    log "== [ЭТАП 1] Чекпоинт $OUT_ROOT/pretrain-xxl/best.tlm уже существует (обучение завершено), пропускаем повторный трейн!"
else
    log "== [ЭТАП 1] Претрейнинг 1.53B модели на трилингвальном корпусе (batch $BATCH × accum $ACCUM, ctx $CTX)..."
    ./target/release/tl-train train \
        --config xxl \
        --tokenizer "$TOKENIZER" \
        --data "$TOKENS_DIR" \
        --gpu true \
        --ctx "$CTX" \
        --batch "$BATCH" \
        --accum "$ACCUM" \
        --steps 3000 \
        --lr 3e-4 \
        --warmup 200 \
        --eval-every 250 \
        --fp16 true \
        --out "$OUT_ROOT/pretrain-xxl"
fi

if [ -f "$OUT_ROOT/pretrain-xxl/best.tlm" ]; then
    PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/best.tlm"
elif [ -f "$OUT_ROOT/pretrain-xxl/last.tlm" ]; then
    PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/last.tlm"
else
    PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/model.tlm"
fi

log "== [ЭТАП 2] Квантование модели в Q4_0 ($PRETRAIN_WEIGHTS)..."
./target/release/tl-train quantize-q4 "$PRETRAIN_WEIGHTS" "$OUT_ROOT/amiya-1.5b-q4.tlm"

log "== [ЭТАП 3] Конвертация в SafeTensors..."
cargo run --release -p tl-convert -- tlm-to-safetensors "$PRETRAIN_WEIGHTS" "$OUT_ROOT/amiya-1.5b.safetensors"

log "== [ЭТАП 4] Загрузка готовой 1.53B модели в Kaggle..."
if command -v kaggle >/dev/null 2>&1; then
    KAGGLE_BUNDLE="$OUT_ROOT/kaggle-bundle"
    mkdir -p "$KAGGLE_BUNDLE"
    cp -v "$OUT_ROOT/amiya-1.5b-q4.tlm" "$KAGGLE_BUNDLE/" || true
    cp -v "$OUT_ROOT/amiya-1.5b.safetensors" "$KAGGLE_BUNDLE/" || true
    cat << EOF > "$KAGGLE_BUNDLE/dataset-metadata.json"
{
  "title": "tinyllm-1.5b-out",
  "id": "$KAGGLE_USERNAME/tinyllm-1.5b-out",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
    log "Публикация датасета $KAGGLE_USERNAME/tinyllm-1.5b-out на Kaggle..."
    kaggle datasets create -p "$KAGGLE_BUNDLE" -u || kaggle datasets version -p "$KAGGLE_BUNDLE" -m "Amiya 1.53B Q4 and SafeTensors" -q || true
fi

log "================================================================="
log "Обучение и упаковка 1.53B модели завершены успешно!"
ls -lh "$OUT_ROOT"
log "================================================================="

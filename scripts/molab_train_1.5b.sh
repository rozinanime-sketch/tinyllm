#!/usr/bin/env bash
# Обучение и SFT дообучение 1.53B модели-собеседника (Amiya Multilingual) в Molab на NVIDIA RTX GPU:
# Архитектура: Config::xxl (1.53B параметров, ctx 1024, d_model 2048, 28 слоёв, 16 голов, 2 KV-головы GQA 8:1, d_ff 7168)
# Данные: Мультиязычный трилингвальный корпус (46.2M токенов) + SFT пары с цитированием (35.5 MB)
#
# Запуск:
#   KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train_1.5b.sh
#   STAGES="sft quantize" KAGGLE_USERNAME=… KAGGLE_KEY=… bash scripts/molab_train_1.5b.sh

set -euo pipefail
cd "$(dirname "$0")/.."

log() { echo "$(date +%T) $*"; }

log "================================================================="
log "Запуск пайплайна обучения 1.53B модели tinyllm (Config::xxl)"
log "================================================================="

# Настройка путей
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"

KAGGLE_USERNAME=${KAGGLE_USERNAME:-arksok}
KAGGLE_KEY=${KAGGLE_KEY:-${KAGGLE_API_TOKEN:-}}
if [ -z "$KAGGLE_KEY" ] && [ -f "$HOME/.kaggle/access_token" ]; then
    KAGGLE_KEY=$(cat "$HOME/.kaggle/access_token")
fi
[ -n "$KAGGLE_KEY" ] || { echo "ошибка: нужен KAGGLE_KEY, KAGGLE_API_TOKEN или файл ~/.kaggle/access_token"; exit 1; }

case "$KAGGLE_KEY" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY" ;; esac
export KAGGLE_USERNAME
export KAGGLE_KEY
export DATA=${DATA:-/root/data}
OUT_ROOT=${OUT_ROOT:-/root/out}
STAGES=${STAGES:-"pretrain sft quantize upload"}
mkdir -p "$DATA" "$OUT_ROOT"

# 1. Проверка системных пакетов glslc / Vulkan (для сборки tl-gpu / шейдеров)
if ! command -v glslc >/dev/null || ! [ -e /usr/include/vulkan/vulkan.h ]; then
    log "Установка системных пакетов (glslc, shaderc, libvulkan-dev)..."
    SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
    $SUDO apt-get -qq update >/dev/null 2>&1 || true
    $SUDO apt-get -qq install -y libvulkan1 libvulkan-dev glslc >/dev/null 2>&1 || \
    $SUDO apt-get -qq install -y shaderc >/dev/null 2>&1 || true
fi

# 2. Проверка и установка Rust toolchain (cargo)
if ! command -v cargo >/dev/null; then
    log "Rust/cargo не найден. Установка Rust toolchain..."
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

# Подготовка директории SFT данных
SFT_DIR="$OUT_ROOT/sft-data"
mkdir -p "$SFT_DIR"
if [ -f "$DATA/sft-v14-ru/train.jsonl" ]; then
    log "Используется русский датасет sft-v14-ru..."
    cp -u "$DATA/sft-v14-ru/train.jsonl" "$SFT_DIR/train.jsonl"
    cp -u "$DATA/sft-v14-ru/eval.jsonl" "$SFT_DIR/eval.jsonl"
elif [ -f "data/sft-v14-ru/train.jsonl" ]; then
    log "Используется локальный русский датасет data/sft-v14-ru..."
    cp -u "data/sft-v14-ru/train.jsonl" "$SFT_DIR/train.jsonl"
    cp -u "data/sft-v14-ru/eval.jsonl" "$SFT_DIR/eval.jsonl"
elif [ -f "$DATA/sft-train.jsonl" ]; then
    cp -u "$DATA/sft-train.jsonl" "$SFT_DIR/train.jsonl"
    cp -u "$DATA/sft-eval.jsonl" "$SFT_DIR/eval.jsonl"
elif [ -f "$DATA/train.jsonl" ]; then
    cp -u "$DATA/train.jsonl" "$SFT_DIR/train.jsonl"
    cp -u "$DATA/eval.jsonl" "$SFT_DIR/eval.jsonl"
fi

export TL_GPU_BACKEND=${TL_GPU_BACKEND:-cuda}

log "Сборка релизных бинарников (tl-train, tl-convert)..."
cargo build --release -p tl-train -p tl-convert

BATCH=${BATCH:-1}
ACCUM=${ACCUM:-32}
CTX=${CTX:-1024}

# Проверяем, есть ли локальные pretrain весы
if [ "${FROM_SCRATCH:-0}" = "1" ]; then
    log "== [РЕЖИМ С НУЛЯ] FROM_SCRATCH=1: предыдущие веса игнорируются, запуск полного pretrain 1.53B..."
    rm -rf "$OUT_ROOT/pretrain-xxl" "$OUT_ROOT/sft-xxl"
elif [ ! -f "$OUT_ROOT/pretrain-xxl/best.tlm" ] && [ ! -f "$OUT_ROOT/pretrain-xxl/last.tlm" ] && [ ! -f "$OUT_ROOT/pretrain-xxl/model.tlm" ]; then
    log "Локальный pretrain не найден. Проверка Kaggle $KAGGLE_USERNAME/tinyllm-15b-out..."
    if kaggle datasets files -d "$KAGGLE_USERNAME/tinyllm-15b-out" 2>/dev/null | grep -q "amiya-1.5b.safetensors"; then
        log "Найден amiya-1.5b.safetensors в Kaggle! Загрузка..."
        mkdir -p "$OUT_ROOT/kaggle-pretrain"
        kaggle datasets download -d "$KAGGLE_USERNAME/tinyllm-15b-out" -p "$OUT_ROOT/kaggle-pretrain" --unzip -q || true
        if [ -f "$OUT_ROOT/kaggle-pretrain/amiya-1.5b.safetensors" ]; then
            log "Конвертация amiya-1.5b.safetensors -> $OUT_ROOT/pretrain-xxl/best.tlm..."
            mkdir -p "$OUT_ROOT/pretrain-xxl"
            ./target/release/tl-convert safetensors-to-tlm "$OUT_ROOT/kaggle-pretrain/amiya-1.5b.safetensors" "$OUT_ROOT/pretrain-xxl/best.tlm" --config xxl
        fi
    fi
fi

# --- ЭТАП 1: PRETRAINING 1.53B ---
if [[ " $STAGES " =~ " pretrain " ]]; then
    if [ -f "$OUT_ROOT/pretrain-xxl/best.tlm" ]; then
        log "Найден существующий $OUT_ROOT/pretrain-xxl/best.tlm. Пропуск этапа pretrain (для обучения с нуля задайте FROM_SCRATCH=1)."
    else
        log "== [ЭТАП 1] Запуск полного претрейнинга 1.53B модели (Config::xxl) на GPU..."
        ./target/release/tl-train train \
            --config xxl \
            --tokenizer "$TOKENIZER" \
            --data "$TOKENS_DIR" \
            --gpu true \
            --ctx "$CTX" \
            --batch "$BATCH" \
            --accum "$ACCUM" \
            --steps 1500 \
            --lr 1.8e-4 \
            --warmup 250 \
            --eval-every 250 \
            --fp16 false \
            --out "$OUT_ROOT/pretrain-xxl"
    fi
fi

# Определение весов pretrain для SFT
if [ -f "$OUT_ROOT/pretrain-xxl/best.tlm" ]; then
    PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/best.tlm"
elif [ -f "$OUT_ROOT/pretrain-xxl/last.tlm" ]; then
    PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/last.tlm"
elif [ -f "$OUT_ROOT/pretrain-xxl/model.tlm" ]; then
    PRETRAIN_WEIGHTS="$OUT_ROOT/pretrain-xxl/model.tlm"
else
    echo "Ошибка: веса претрейна не найдены в $OUT_ROOT/pretrain-xxl/"; exit 1
fi

# --- ЭТАП 2: SFT FINE-TUNING (ДИАЛОГОВОЕ ОБУЧЕНИЕ С ЦИТИРОВАНИЕМ) ---
if [[ " $STAGES " =~ " sft " ]]; then
    log "================================================================="
    log "== [ЭТАП 2] Запуск SFT диалогового дообучения 1.53B модели..."
    log "   Инициализация: $PRETRAIN_WEIGHTS"
    log "   Данные: $SFT_DIR (train.jsonl: $(wc -l < "$SFT_DIR/train.jsonl") строк)"
    log "================================================================="

    ./target/release/tl-train sft \
        --init "$PRETRAIN_WEIGHTS" \
        --tokenizer "$TOKENIZER" \
        --data "$SFT_DIR" \
        --gpu true \
        --ctx "$CTX" \
        --batch "$BATCH" \
        --accum "$ACCUM" \
        --steps 2000 \
        --lr 1.0e-4 \
        --warmup 100 \
        --eval-every 250 \
        --eval-qa 50 \
        --fp16 false \
        --out "$OUT_ROOT/sft-xxl"
fi

# Определение финальных весов SFT
if [ -f "$OUT_ROOT/sft-xxl/best.tlm" ]; then
    FINAL_WEIGHTS="$OUT_ROOT/sft-xxl/best.tlm"
elif [ -f "$OUT_ROOT/sft-xxl/last.tlm" ]; then
    FINAL_WEIGHTS="$OUT_ROOT/sft-xxl/last.tlm"
else
    FINAL_WEIGHTS="$PRETRAIN_WEIGHTS"
fi

# --- ЭТАП 3: КВАНТОВАНИЕ И КОНВЕРТАЦИЯ В SAFETENSORS ---
if [[ " $STAGES " =~ " quantize " ]]; then
    log "================================================================="
    log "== [ЭТАП 3] Квантование обученной модели ($FINAL_WEIGHTS)..."
    log "================================================================="

    log "1. Квантование в INT8 Q8_0 -> $OUT_ROOT/amiya-1.5b-q8.tlm..."
    ./target/release/tl-train quantize "$FINAL_WEIGHTS" "$OUT_ROOT/amiya-1.5b-q8.tlm"

    log "2. Квантование в 4-бит Q4_0 -> $OUT_ROOT/amiya-1.5b-q4.tlm..."
    ./target/release/tl-train quantize-q4 "$FINAL_WEIGHTS" "$OUT_ROOT/amiya-1.5b-q4.tlm"

    log "3. Конвертация FP32 в SafeTensors -> $OUT_ROOT/amiya-1.5b.safetensors..."
    ./target/release/tl-convert tlm-to-safetensors "$FINAL_WEIGHTS" "$OUT_ROOT/amiya-1.5b.safetensors"
fi

# --- ЭТАП 4: ВЫГРУЗКА В KAGGLE DATASET ---
if [[ " $STAGES " =~ " upload " ]] && command -v kaggle >/dev/null 2>&1; then
    log "================================================================="
    log "== [ЭТАП 4] Публикация готовой 1.53B SFT модели на Kaggle..."
    log "================================================================="

    KAGGLE_BUNDLE="$OUT_ROOT/kaggle-bundle"
    mkdir -p "$KAGGLE_BUNDLE"
    [ -f "$OUT_ROOT/amiya-1.5b-q4.tlm" ] && cp -v "$OUT_ROOT/amiya-1.5b-q4.tlm" "$KAGGLE_BUNDLE/"
    [ -f "$OUT_ROOT/amiya-1.5b-q8.tlm" ] && cp -v "$OUT_ROOT/amiya-1.5b-q8.tlm" "$KAGGLE_BUNDLE/"
    [ -f "$OUT_ROOT/amiya-1.5b.safetensors" ] && cp -v "$OUT_ROOT/amiya-1.5b.safetensors" "$KAGGLE_BUNDLE/"
    [ -f "$OUT_ROOT/sft-xxl/train.log" ] && cp -v "$OUT_ROOT/sft-xxl/train.log" "$KAGGLE_BUNDLE/sft-train.log"
    cat << EOF > "$KAGGLE_BUNDLE/dataset-metadata.json"
{
  "title": "tinyllm-15b-out",
  "id": "$KAGGLE_USERNAME/tinyllm-15b-out",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
    log "Публикация $KAGGLE_USERNAME/tinyllm-15b-out на Kaggle..."
    kaggle datasets create -p "$KAGGLE_BUNDLE" -u || kaggle datasets version -p "$KAGGLE_BUNDLE" -m "Amiya 1.53B SFT Q8, Q4 and SafeTensors" -q || true
fi

log "================================================================="
log "Обучение и упаковка 1.53B модели успешно завершены!"
ls -lh "$OUT_ROOT"
log "================================================================="

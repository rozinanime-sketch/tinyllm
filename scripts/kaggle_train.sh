#!/usr/bin/env bash
# Обучение на облачной машине (Kaggle, Colab, арендованная VM): ставит пакеты и Rust, собирает
# проект (без Vulkan — с CUDA), находит данные в приватном датасете и запускает tl-train.
# Результат — в OUT (на Kaggle /kaggle/working/out сохраняется в Output блокнота).
#
#   bash scripts/kaggle_train.sh sft   --init medium-copy-2026.tlm --data sft-v12 --steps 10000 [ещё флаги tl-train]
#   bash scripts/kaggle_train.sh train --init ... --data tokens-2026 ...
#
# Пути в --init, --data, --tokenizer, --qa-data — имена внутри датасета (ищутся в /kaggle/input
# или в DATA=...); --tokenizer по умолчанию arknights-ru-4k.bpe.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:?usage: kaggle_train.sh sft|train [tl-train flags]}
shift
OUT=${OUT:-/kaggle/working/out}
mkdir -p "$OUT"
log() { echo "$(date +%T) $*"; }

# данные: каталог датасета (там лежит словарь)
if [ -z "${DATA:-}" ]; then
    BPE=$(find /kaggle/input \( -name 'arknights-ru-4k.bpe' -o -name 'arknights-v3-8k.bpe' -o -name '*.bpe' \) 2>/dev/null | head -1)
    [ -n "$BPE" ] || { echo "no dataset with *.bpe in /kaggle/input: add tinyllm-data as input"; exit 1; }
    DATA=$(dirname "$BPE")
fi
log "data: $DATA"

# сборка: пакеты и Rust — только если их ещё нет (повторный запуск в той же сессии быстрый)
if ! command -v glslc >/dev/null || ! [ -e /usr/include/vulkan/vulkan.h ]; then
    log "packages"
    SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
    $SUDO apt-get -qq update >/dev/null 2>&1 || true
    $SUDO apt-get -qq install -y libvulkan1 libvulkan-dev glslc >/dev/null 2>&1 || $SUDO apt-get -qq install -y shaderc >/dev/null
fi
if ! command -v cargo >/dev/null; then
    [ -f "$HOME/.cargo/env" ] || [ -f "/root/.cargo/env" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
    [ -f "/root/.cargo/env" ] && . "/root/.cargo/env"
fi
export PATH="$PATH:/root/.cargo/bin:$HOME/.cargo/bin:/usr/local/cuda/bin"
# Vulkan в контейнере обычно нет — сразу CUDA, если не сказано иначе
export TL_GPU_BACKEND=${TL_GPU_BACKEND:-cuda}
log "build (backend $TL_GPU_BACKEND)"
cargo build --release -q -p tl-train

# имена из датасета -> полные пути
args=()
has_tok=0
while [ $# -gt 0 ]; do
    case "$1" in
        --data|--qa-data)
            # пары SFT и токены в датасете — плоскими файлами (sft-v12-train.jsonl, -eval.jsonl):
            # tl-train ждёт каталог с train.jsonl и eval.jsonl (train.bin, val.bin) — из ссылок
            if [ ! -d "$DATA/$2" ] && [ -f "$DATA/$2-train.jsonl" ]; then
                mkdir -p "/tmp/$2"
                ln -sf "$DATA/$2-train.jsonl" "/tmp/$2/train.jsonl"
                ln -sf "$DATA/$2-eval.jsonl" "/tmp/$2/eval.jsonl"
                args+=("$1" "/tmp/$2")
            elif [ ! -d "$DATA/$2" ] && [ -f "$DATA/$2-train.bin" ]; then
                # токены корпуса так же: tokens-v3-fineweb-train.bin, -val.bin
                mkdir -p "/tmp/$2"
                ln -sf "$DATA/$2-train.bin" "/tmp/$2/train.bin"
                ln -sf "$DATA/$2-val.bin" "/tmp/$2/val.bin"
                args+=("$1" "/tmp/$2")
            else
                args+=("$1" "$DATA/$2")
            fi
            shift 2 ;;
        --init|--tokenizer)
            [ "$1" = --tokenizer ] && has_tok=1
            # полный путь (модель прошлого этапа в /kaggle/working) — как есть, иначе — из датасета
            case "$2" in /*) args+=("$1" "$2") ;; *) args+=("$1" "$DATA/$2") ;; esac
            shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
[ $has_tok = 1 ] || args+=(--tokenizer "$DATA/${TOKENIZER:-arknights-ru-4k.bpe}")

log "tl-train $MODE ${args[*]}"
./target/release/tl-train "$MODE" "${args[@]}" --gpu true --out "$OUT" 2>&1 | tee "$OUT/train.log" \
    | grep --line-buffered -E "^step +[0-9]*000/|eval step|done|error|panic|model:|training on"
log "done: $(ls "$OUT")"

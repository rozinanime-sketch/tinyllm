#!/usr/bin/env bash
# Работает ли наш GPU-код (свой Vulkan) на облачной машине: Kaggle, Colab или арендованная VM.
# Ставит Vulkan и glslc, при надобности прописывает Vulkan драйверу NVIDIA, собирает проект и
# гоняет тесты GPU (умножение матриц, внимание и прочее — сверка с процессором). Данные игры
# не нужны. Запуск из корня репозитория: bash scripts/cloud_check.sh
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo; echo "=== $*"; }

say "GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "no NVIDIA GPU: turn on a GPU accelerator"; exit 1; }

say "packages: Vulkan loader, tools, glslc"
SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
$SUDO apt-get -qq update >/dev/null
$SUDO apt-get -qq install -y libvulkan1 libvulkan-dev vulkan-tools libxext6 >/dev/null
$SUDO apt-get -qq install -y glslc >/dev/null 2>&1 || echo "no glslc package — trying shaderc from Ubuntu universe"
command -v glslc >/dev/null || { $SUDO apt-get -qq install -y shaderc >/dev/null 2>&1; }
command -v glslc >/dev/null && glslc --version | head -1 || { echo "FAIL: glslc not found"; exit 1; }

say "Vulkan ICD of the NVIDIA driver"
# в контейнере драйвер смонтирован без файла ICD: Vulkan не знает, где драйвер — прописываем сами
ICD=$(ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null | head -1)
if [ -z "$ICD" ]; then
    LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia\.so\.0' | head -1)
    [ -z "$LIB" ] && LIB=$(find / -name 'libGLX_nvidia.so.0' -not -path '*/proc/*' 2>/dev/null | head -1)
    if [ -z "$LIB" ]; then
        echo "FAIL: the driver has no libGLX_nvidia.so.0 here — Vulkan is not available on this machine"
        ls /usr/lib/x86_64-linux-gnu/ | grep -i nvidia | head -20
        exit 1
    fi
    echo "driver library: $LIB"
    $SUDO mkdir -p /usr/share/vulkan/icd.d
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s","api_version":"1.3.0"}}\n' "$LIB" \
        | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json
else
    echo "found $ICD"
fi
vk_ok() { vulkaninfo --summary 2>&1 | grep -q "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"; }
if ! vk_ok; then
    vulkaninfo --summary 2>&1 | grep -E "ERROR" | head -3
    say "Vulkan does not see the GPU: trying the graphics part of the same driver version"
    bash scripts/cloud_vulkan_fix.sh || true
fi
vulkaninfo --summary 2>&1 | grep -E "deviceName|deviceType|apiVersion|driverName" | head -10
if ! vk_ok; then
    # контейнер без графической части драйвера (Kaggle, Colab): работаем через CUDA
    echo "Vulkan is not available here — using the CUDA backend"
    export TL_GPU_BACKEND=cuda
    export PATH="$PATH:/usr/local/cuda/bin"
    command -v nvcc >/dev/null && nvcc --version | tail -1 || { echo "FAIL: no nvcc for the CUDA kernels"; exit 1; }
fi

say "Rust"
if ! command -v cargo >/dev/null; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    . "$HOME/.cargo/env"
fi
cargo --version

say "build and GPU tests (backend: ${TL_GPU_BACKEND:-vulkan})"
export TL_GPU_REQUIRE=1  # тесты без GPU — ошибка, а не тихий пропуск
cargo test --release -q -p tl-gpu 2>&1 | grep -E "test result|FAILED|panicked|error" | head -20
cargo test --release -q -p tl-model --test gpu 2>&1 | grep -E "test result|FAILED|panicked|error" | head -20

say "speed: matmul benchmark"
cargo run --release -q -p tl-gpu --example bench_gemm 2>&1 | tail -8 || echo "(no bench_gemm example)"
echo; echo "done"

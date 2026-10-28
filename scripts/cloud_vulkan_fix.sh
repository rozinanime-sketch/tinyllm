#!/usr/bin/env bash
# Vulkan в контейнере, где драйвер NVIDIA смонтирован только для вычислений (Kaggle, Colab):
# vkCreateInstance падает с ERROR_INCOMPATIBLE_DRIVER. Сначала — устройство /dev/nvidia-modeset
# (на Kaggle дело в нём), потом — если графической части драйвера нет (libnvidia-glcore…). Берём официальный драйвер той же
# версии, распаковываем без установки (модуль ядра уже работает) и показываем Vulkan его
# библиотеки. Только для своей арендованной/облачной машины; запускает scripts/cloud_check.sh.
set -euo pipefail
SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
# без /dev/nvidia-modeset драйвер не открывает Vulkan (vkCreateInstance -> INCOMPATIBLE_DRIVER),
# а контейнер «только для вычислений» его не пробрасывает: создаём (195:254 — тот же драйвер)
if [ ! -e /dev/nvidia-modeset ]; then
    $SUDO mknod -m 666 /dev/nvidia-modeset c 195 254 && echo "created /dev/nvidia-modeset" || echo "cannot create /dev/nvidia-modeset"
fi
if vulkaninfo --summary 2>&1 | grep -q "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"; then
    echo "Vulkan works with /dev/nvidia-modeset"
    exit 0
fi
VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
DIR=/opt/nvidia-vulkan-$VER
echo "driver $VER -> $DIR"
if [ ! -f "$DIR/libGLX_nvidia.so.$VER" ]; then
    RUN=/tmp/NVIDIA-Linux-x86_64-$VER.run
    for url in "https://us.download.nvidia.com/tesla/$VER/NVIDIA-Linux-x86_64-$VER.run" \
               "https://us.download.nvidia.com/XFree86/Linux-x86_64/$VER/NVIDIA-Linux-x86_64-$VER.run"; do
        curl -fsSL -o "$RUN" "$url" && break || rm -f "$RUN"
    done
    [ -f "$RUN" ] || { echo "FAIL: no driver $VER on download.nvidia.com"; exit 1; }
    sh "$RUN" --extract-only --target /tmp/nvidia-$VER >/dev/null
    $SUDO mkdir -p "$DIR"
    # пользовательские библиотеки драйвера (без 32-битных и без модуля ядра)
    $SUDO cp /tmp/nvidia-$VER/lib*.so.$VER "$DIR"/
    $SUDO ldconfig -n "$DIR"   # ссылки по soname: libGLX_nvidia.so.0 и т. п.
    rm -rf /tmp/nvidia-$VER "$RUN"
fi
# свои библиотеки — раньше смонтированных (у тех нет графической части)
echo "$DIR" | $SUDO tee /etc/ld.so.conf.d/000-nvidia-vulkan.conf >/dev/null
$SUDO ldconfig
$SUDO mkdir -p /usr/share/vulkan/icd.d
printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s/libGLX_nvidia.so.0","api_version":"1.3.0"}}\n' "$DIR" \
    | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json

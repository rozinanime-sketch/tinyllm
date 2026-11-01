#!/usr/bin/env bash
# ==============================================================================
# TinyLLM Host CPU Optimizer
# Настраивает Linux хост на максимальную производительность без джиттера:
# 1. Выставляет CPU scaling_governor в режим performance для всех ядер.
# 2. Выставляет energy_performance_preference в режим performance.
# 3. Минимизирует латентность перехода процессора из C-states (холодный старт).
# ==============================================================================

set -e

echo "=== [TinyLLM Host CPU Optimization] ==="

# 1. Проверка прав суперпользователя (root)
if [ "$EUID" -ne 0 ]; then
    echo "[!] Для применения системных изменений требуются права root."
    echo "[!] Перезапустите скрипт через: sudo bash $0"
    echo ""
    echo "Текущие настройки системы:"
    if [ -f /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
        echo "  - Текущий governor (cpu0): $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    fi
    exit 1
fi

echo "[*] Настройка CPU Governors в режим 'performance'..."
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [ -f "$gov" ]; then
        echo "performance" > "$gov" 2>/dev/null || true
    fi
done

echo "[*] Настройка Energy Performance Preference в 'performance'..."
for epp in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    if [ -f "$epp" ]; then
        echo "performance" > "$epp" 2>/dev/null || true
    fi
done

echo "[*] Отключение глубоких C-states (C6/C7) для устранения задержек первого токена..."
for state in /sys/devices/system/cpu/cpu*/cpuidle/state[3-9]/disable; do
    if [ -f "$state" ]; then
        echo "1" > "$state" 2>/dev/null || true
    fi
done

echo "[+] Оптимизация завершена успешно!"
echo "  - Активный governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo 'N/A')"
echo "  - Доступные ядра: $(nproc)"

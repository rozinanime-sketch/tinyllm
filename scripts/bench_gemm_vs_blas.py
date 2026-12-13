#!/usr/bin/env python3
"""GEMM против BLAS: скорость нашего `gemm` и numpy на одних формах.

Половина «уровня tl-boost» — это скорость рядом с индустриальной реализацией.
numpy зовёт OpenBLAS (или другой BLAS), то есть это тот же эталон, что cuBLAS/BLAS.

    python3 scripts/bench_gemm_vs_blas.py

Запускает `cargo run --release -p tl-tensor --example bench_gemm_gflops`,
затем меряет numpy на тех же формах и печатает отношение.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_rust() -> dict[tuple[int, int, int], float]:
    out = subprocess.run(
        ["cargo", "run", "-q", "--release", "-p", "tl-tensor", "--example", "bench_gemm_gflops"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"cargo упал:\n{out.stderr[-2000:]}")

    result = {}
    for line in out.stdout.splitlines():
        match = re.fullmatch(r"(\d+)x(\d+)x(\d+)\t([\d.]+)\t(\d+)", line.strip())
        if match:
            m, k, n = (int(match.group(i)) for i in (1, 2, 3))
            result[(m, k, n)] = float(match.group(4))
    if not result:
        raise SystemExit(f"не разобрал вывод:\n{out.stdout[-2000:]}")
    return result


def run_numpy(shapes) -> dict[tuple[int, int, int], float]:
    result = {}
    for (m, k, n) in shapes:
        a = np.full((m, k), 0.5, dtype=np.float32)
        b = np.full((k, n), 0.25, dtype=np.float32)
        out = np.empty((m, n), dtype=np.float32)  # как в Rust: буфер переиспользуется
        np.matmul(a, b, out=out)  # прогрев

        flops = 2.0 * m * k * n
        best = 0.0
        for _ in range(3):
            started = time.perf_counter()
            count = 0
            while time.perf_counter() - started < 0.3:
                np.matmul(a, b, out=out)
                count += 1
            secs = time.perf_counter() - started
            best = max(best, flops * count / secs / 1e9)
        result[(m, k, n)] = best
    return result


def main() -> int:
    rust = run_rust()
    shapes = sorted(rust)
    blas = run_numpy(shapes)

    print(f"{'форма':<16} {'наш':>10} {'BLAS':>10} {'отношение':>11}")
    print("-" * 50)
    ratios = []
    for shape in shapes:
        label = "x".join(str(v) for v in shape)
        ratio = rust[shape] / blas[shape] if blas[shape] else 0.0
        ratios.append(ratio)
        print(f"{label:<16} {rust[shape]:9.2f}  {blas[shape]:9.2f}  {ratio:10.2f}x")

    print("-" * 50)
    print("GFLOPS; отношение < 1 значит наш медленнее BLAS")
    print(f"среднее отношение: {sum(ratios) / len(ratios):.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())

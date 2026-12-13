#!/usr/bin/env python3
"""Свип размеров плиток GEMM (NC, KC) — «бесплатный» прирост без правки ядра.

Запускает `bench_gemm_gflops` с разными `TL_GEMM_NC` / `TL_GEMM_KC` и печатает
лучший результат по каждой форме.

    python3 scripts/sweep_gemm_blocks.py
    python3 scripts/sweep_gemm_blocks.py --nc 128,256,512 --kc 128,256,512,1024
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINE = re.compile(r"(\d+)x(\d+)x(\d+)\t([\d.]+)\t")


def run(nc: int, kc: int) -> dict[str, float]:
    env = dict(os.environ, TL_GEMM_NC=str(nc), TL_GEMM_KC=str(kc))
    out = subprocess.run(
        ["cargo", "run", "-q", "--release", "-p", "tl-tensor", "--example", "bench_gemm_gflops"],
        cwd=ROOT, capture_output=True, text=True, env=env,
    )
    if out.returncode != 0:
        raise SystemExit(f"NC={nc} KC={kc}: cargo упал\n{out.stderr[-1500:]}")
    return {f"{m}x{k}x{n}": float(v) for m, k, n, v in LINE.findall(out.stdout)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc", default="128,256,512")
    parser.add_argument("--kc", default="128,256,512,1024")
    args = parser.parse_args()

    ncs = [int(v) for v in args.nc.split(",")]
    kcs = [int(v) for v in args.kc.split(",")]

    results: dict[tuple[int, int], dict[str, float]] = {}
    for nc in ncs:
        for kc in kcs:
            print(f"  NC={nc:<4} KC={kc:<5} ...", end="", flush=True)
            results[(nc, kc)] = run(nc, kc)
            print(" ok")

    shapes = sorted(next(iter(results.values())), key=lambda s: tuple(int(x) for x in s.split("x")))
    header = "  ".join(f"{s:>17}" for s in shapes)
    print(f"\n{'NC':>5} {'KC':>5}  {header}")
    print("-" * (12 + 19 * len(shapes)))
    best = {s: (-1.0, (0, 0)) for s in shapes}
    for (nc, kc), values in results.items():
        cells = []
        for s in shapes:
            v = values[s]
            if v > best[s][0]:
                best[s] = (v, (nc, kc))
            cells.append(f"{v:17.1f}")
        print(f"{nc:>5} {kc:>5}  " + "  ".join(cells))

    print("-" * (12 + 19 * len(shapes)))
    print("лучшее по формам:")
    for s in shapes:
        v, (nc, kc) = best[s]
        print(f"  {s:<17} {v:8.1f} GFLOPS   при NC={nc}, KC={kc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

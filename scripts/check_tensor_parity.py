#!/usr/bin/env python3
"""Сверка операций tl-tensor с numpy — эталон, как у tl-boost с LightGBM.

Данные пишет `cargo run --release -p tl-tensor --example parity_dump`:
`data/parity/*.bin` (little-endian float32) и манифест `data/parity/cases.txt`.
Здесь для каждого входа считается эталон на numpy и сравнивается с выходом Rust.

    python3 scripts/check_tensor_parity.py
    python3 scripts/check_tensor_parity.py --tol 1e-6

Код возврата 1, если хоть один кейс расходится сильнее допуска.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data" / "parity"

# Константы обязаны совпадать с crates/tl-tensor/src/ops.rs
GELU_C = np.float32(0.797_884_6)  # sqrt(2/pi)
GELU_A = np.float32(0.044_715)


def load(name: str, shape: tuple[int, ...]) -> np.ndarray:
    path = DIR / f"{name}.bin"
    data = np.fromfile(path, dtype="<f4")
    if data.size != int(np.prod(shape)):
        raise SystemExit(f"{path}: {data.size} значений, ожидалось {np.prod(shape)}")
    return data.reshape(shape).astype(np.float32)


def parse_shape(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split("x") if v)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def causal_softmax(x: np.ndarray, scale: float) -> np.ndarray:
    t = x.shape[-1]
    scores = (x * np.float32(scale)).astype(np.float32)
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    scores = np.where(mask, np.float32(-np.inf), scores)
    return softmax(scores)


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    ms = (x * x).mean(axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(ms + np.float32(eps))).astype(np.float32)
    return (x * inv * gamma).astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    inner = GELU_C * (x + GELU_A * x * x * x)
    return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(inner))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x / (np.float32(1.0) + np.exp(-x))).astype(np.float32)


def ids(n: int, modulo: int) -> list[int]:
    """Та же формула, что в parity_dump.rs."""
    return [(i * 3 + 1) % modulo for i in range(n)]


def reference(case: str, op: str, inputs: list[np.ndarray]) -> np.ndarray:
    name, _, args = op.partition(":")

    if name == "matmul":
        return np.matmul(inputs[0], inputs[1]).astype(np.float32)
    if name == "add":
        return (inputs[0] + inputs[1]).astype(np.float32)
    if name == "mul":
        return (inputs[0] * inputs[1]).astype(np.float32)
    if name == "softmax":
        return softmax(inputs[0])
    if name == "causal_softmax":
        return causal_softmax(inputs[0], float(args))
    if name == "rms_norm":
        return rms_norm(inputs[0], inputs[1], float(args))
    if name == "gelu":
        return gelu(inputs[0])
    if name == "silu":
        return silu(inputs[0])
    if name == "sum_last":
        return inputs[0].sum(axis=-1, keepdims=True).astype(np.float32)
    if name == "embedding":
        n, modulo = (int(v) for v in args.split(","))
        return inputs[0][ids(n, modulo)].astype(np.float32)
    if name == "cross_entropy":
        n, modulo = (int(v) for v in args.split(","))
        logits, targets = inputs[0], ids(n, modulo)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        lse = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        picked = np.take_along_axis(shifted, np.array(targets)[:, None], axis=-1)
        return np.array([(lse - picked).mean()], dtype=np.float32)
    raise SystemExit(f"неизвестная операция: {op}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tol", type=float, default=2e-5, help="допуск по абсолютной разнице")
    args = parser.parse_args()

    manifest = DIR / "cases.txt"
    if not manifest.exists():
        raise SystemExit(f"нет {manifest}: сначала прогони parity_dump")

    rows = []
    failed = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case, op, shapes_text, out_shape_text = line.split("|")
        in_shapes = [parse_shape(s) for s in shapes_text.split(";") if s]
        out_shape = parse_shape(out_shape_text)

        inputs = [load(f"{case}.in{i}", shape) for i, shape in enumerate(in_shapes)]
        actual = load(f"{case}.out", out_shape)
        expected = reference(case, op, inputs).reshape(actual.shape)

        diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        max_abs = float(diff.max()) if diff.size else 0.0
        scale = np.maximum(np.abs(expected.astype(np.float64)), 1e-6)
        max_rel = float((diff / scale).max()) if diff.size else 0.0
        ok = max_abs <= args.tol
        failed += 0 if ok else 1
        rows.append((case, op.split(":")[0], max_abs, max_rel, ok))

    width = max(len(r[0]) for r in rows)
    print(f"{'кейс':<{width}}  {'операция':<16} {'max|Δ|':>10} {'max отн.':>10}  статус")
    print("-" * (width + 44))
    for case, op, max_abs, max_rel, ok in rows:
        print(f"{case:<{width}}  {op:<16} {max_abs:10.2e} {max_rel:10.2e}  {'ok' if ok else 'FAIL'}")

    worst = max(r[2] for r in rows)
    print("-" * (width + 44))
    print(f"кейсов: {len(rows)}, провалено: {failed}, худшее расхождение: {worst:.2e}, допуск: {args.tol:.0e}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

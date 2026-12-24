#!/usr/bin/env python3
"""Tiny 1-epoch CPU smoke train for CI (both sequence architectures, < 60 s)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.torch_models import (  # noqa: E402
    GRUClassifier,
    TransformerClassifier,
    predict,
    train_model,
)

N_NUM = 15
CARDS = [4, 7]


def make(n: int, max_len: int = 10, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(3, max_len + 1, size=n).astype(np.int64)
    x_num = np.zeros((n, max_len, N_NUM), dtype=np.float32)
    x_cat = np.zeros((n, max_len, 2), dtype=np.int64)
    for i, L in enumerate(lengths):
        x_num[i, :L] = rng.normal(size=(L, N_NUM)).astype(np.float32)
        x_cat[i, :L, 0] = rng.integers(1, 4, size=L)
        x_cat[i, :L, 1] = rng.integers(1, 7, size=L)
    return {
        "x_num": x_num,
        "x_cat": x_cat,
        "lengths": lengths,
        "y": (rng.random(n) < 0.3).astype(np.float32),
    }


def main() -> int:
    t0 = time.perf_counter()
    train = make(64, seed=1)
    val = make(24, seed=2)

    gru = GRUClassifier(N_NUM, CARDS, emb_dim=4, hidden=16, dropout=0.1)
    gi = train_model(gru, train, val, seed=7, epochs=1, batch_size=32, lr=1e-2, threads=1)
    trf = TransformerClassifier(
        N_NUM, CARDS, emb_dim=4, d_model=16, nhead=4, dim_feedforward=32,
        max_len=10, dropout=0.1,
    )
    ti = train_model(trf, train, val, seed=7, epochs=1, batch_size=32, lr=1e-2, threads=1)

    p1, p2 = predict(gru, val), predict(trf, val)
    for p in (p1, p2):
        assert np.all(np.isfinite(p))
        assert np.all((p >= 0) & (p <= 1))
    elapsed = time.perf_counter() - t0
    print(
        f"smoke train OK: gru 1-epoch loss {gi['history'][0]['train_loss']:.4f}, "
        f"transformer 1-epoch loss {ti['history'][0]['train_loss']:.4f}, {elapsed:.2f}s"
    )
    assert elapsed < 60.0, "smoke train exceeded 60 s budget"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

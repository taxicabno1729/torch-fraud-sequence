"""Sequence classifiers: shapes, padding invariance, seeded training, TorchScript."""
import time

import numpy as np
import pytest
import torch

from src.torch_models import (
    GRUClassifier,
    TransformerClassifier,
    predict,
    train_model,
)

N_NUM = 15
CARDS = [4, 7]


def make_data(n=32, max_len=8, seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(2, max_len + 1, size=n).astype(np.int64)
    x_num = np.zeros((n, max_len, N_NUM), dtype=np.float32)
    x_cat = np.zeros((n, max_len, 2), dtype=np.int64)
    for i, L in enumerate(lengths):
        x_num[i, :L] = rng.normal(size=(L, N_NUM)).astype(np.float32)
        x_cat[i, :L, 0] = rng.integers(1, 4, size=L)
        x_cat[i, :L, 1] = rng.integers(1, 7, size=L)
    y = (rng.random(n) < 0.3).astype(np.float32)
    return {"x_num": x_num, "x_cat": x_cat, "lengths": lengths, "y": y}


def make_model(kind):
    torch.manual_seed(7)
    if kind == "gru":
        return GRUClassifier(N_NUM, CARDS, emb_dim=4, hidden=16, dropout=0.1)
    return TransformerClassifier(
        N_NUM, CARDS, emb_dim=4, d_model=16, nhead=4, dim_feedforward=32,
        max_len=8, dropout=0.1,
    )


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_forward_shapes_and_probability_range(kind):
    model = make_model(kind)
    data = make_data(n=20)
    model.eval()
    with torch.no_grad():
        out = model(
            torch.from_numpy(data["x_num"]),
            torch.from_numpy(data["x_cat"]),
            torch.from_numpy(data["lengths"]),
        )
    assert out.shape == (20,)
    p = predict(model, data)
    assert p.shape == (20,)
    assert np.all((p >= 0) & (p <= 1))


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_padding_values_do_not_change_predictions(kind):
    model = make_model(kind)
    model.eval()
    data = make_data(n=16)
    after = {k: v.copy() for k, v in data.items()}
    for i, L in enumerate(data["lengths"]):
        after["x_num"][i, L:] = 123.0  # garbage in padded positions
        after["x_cat"][i, L:] = 3
    p1 = predict(model, data)
    p2 = predict(model, after)
    assert np.allclose(p1, p2, atol=1e-5)


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_seeded_training_is_deterministic(kind):
    train = make_data(n=64, seed=1)
    val = make_data(n=24, seed=2)
    t0 = time.perf_counter()
    m1 = make_model(kind)
    i1 = train_model(m1, train, val, seed=7, epochs=3, batch_size=16, lr=1e-2, patience=2)
    p1 = predict(m1, val)
    m2 = make_model(kind)
    i2 = train_model(m2, train, val, seed=7, epochs=3, batch_size=16, lr=1e-2, patience=2)
    p2 = predict(m2, val)
    elapsed = time.perf_counter() - t0
    assert np.allclose(p1, p2, atol=1e-5)
    assert i1["history"] == i2["history"]
    assert i1["best_epoch"] == i2["best_epoch"]
    assert 1 <= i1["best_epoch"] <= i1["epochs_run"] <= 3
    assert i1["n_parameters"] > 0
    assert np.all(np.isfinite(p1))
    assert elapsed < 60.0  # tiny-model smoke budget


def test_gru_torchscript_roundtrip(tmp_path):
    model = make_model("gru")
    model.eval()
    data = make_data(n=8)
    example = (
        torch.from_numpy(data["x_num"]),
        torch.from_numpy(data["x_cat"]),
        torch.from_numpy(data["lengths"]),
    )
    traced = torch.jit.trace(model, example)
    path = tmp_path / "gru.pt"
    traced.save(str(path))
    loaded = torch.jit.load(str(path))
    loaded.eval()
    with torch.no_grad():
        eager = torch.sigmoid(model(*example)).numpy()
        scripted = torch.sigmoid(loaded(*example)).numpy()
    assert np.allclose(eager, scripted, atol=1e-5)


def test_same_seed_same_init():
    a = make_model("gru")
    b = make_model("gru")
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)

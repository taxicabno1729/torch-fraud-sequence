#!/usr/bin/env python3
"""Train baselines + PyTorch sequence models and evaluate on the temporal test month.

Protocol
--------
- Account-disjoint, time-disjoint windows: train Sep-2026, val Oct-2026, test Nov-2026.
- Test metrics are reported at thresholds selected on the validation month only:
  F1-optimal, >=95%-precision floor, and a 10%-capacity cut.
- Model selection: highest validation PR-AUC, chosen before test numbers are read.

    python3 -m src.train_all
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features import (
    ACCOUNT_FEATURES,
    CATEGORICAL_COLS,
    RAW_EVENT_FEATURES,
    account_features,
    build_sequences,
    compute_event_features,
    fit_event_scaler,
    fit_vocab,
)
from src.metrics import (
    evaluate_model,
    pr_auc,
    reliability_curve,
    roc_auc,
    select_thresholds,
)
from src.torch_models import GRUClassifier, TransformerClassifier, predict, train_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results.json"
ARTIFACTS = ROOT / "artifacts"
PREPROCESSOR = ARTIFACTS / "preprocessor.json"

SEED = 42
CAPACITY_FRACTION = 0.10
PRECISION_FLOOR = 0.95
EPOCHS = 25
BATCH_SIZE = 64
LR = 3e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5
THREADS = 1
SPLITS = ("train", "val", "test")


def by_fraud_type(y: np.ndarray, scores: np.ndarray, fraud_type: np.ndarray, threshold: float) -> dict:
    pred = np.asarray(scores) >= threshold
    out: dict = {"threshold": round(float(threshold), 6)}
    for t in ("ato", "card_testing"):
        m = fraud_type == t
        if m.any():
            out[t] = {
                "n": int(m.sum()),
                "flagged": int(pred[m].sum()),
                "recall": round(float(pred[m].mean()), 4),
            }
    m0 = fraud_type == "none"
    out["none_false_positive_rate"] = round(float(pred[m0].mean()), 4) if m0.any() else None
    out["none_n"] = int(m0.sum())
    return out


def main() -> int:
    accounts = pd.read_csv(DATA / "accounts.csv")
    events = pd.read_csv(DATA / "events.csv")

    feat = compute_event_features(events, accounts)
    acc_feat = account_features(feat)

    train_events = feat[feat["split"] == "train"]
    vocab = fit_vocab(train_events)
    scaler = fit_event_scaler(train_events)
    max_len = int(accounts["n_events"].max())

    seqs = {s: build_sequences(accounts, feat, s, scaler, vocab, max_len) for s in SPLITS}
    acct = {
        s: accounts[accounts["split"] == s].reset_index(drop=True) for s in SPLITS
    }
    y = {s: acct[s]["compromised"].to_numpy(dtype=int) for s in SPLITS}
    ftype = {s: acct[s]["fraud_type"].to_numpy() for s in SPLITS}
    for s in SPLITS:
        assert acct[s]["account_id"].tolist() == seqs[s]["account_ids"]

    models: dict[str, dict] = {}

    def add_model(name: str, p_val: np.ndarray, p_test: np.ndarray, extra: dict | None = None) -> None:
        thresholds = select_thresholds(
            y["val"], p_val, CAPACITY_FRACTION, PRECISION_FLOOR
        )
        test_metrics = evaluate_model(
            y["test"], p_test, thresholds, CAPACITY_FRACTION, PRECISION_FLOOR
        )
        entry = {
            "val": {
                "roc_auc": round(roc_auc(y["val"], p_val), 4),
                "pr_auc": round(pr_auc(y["val"], p_val), 4),
                "positive_rate": round(float(y["val"].mean()), 4),
            },
            "test": test_metrics,
            "thresholds": {
                k: (None if v is None else round(float(v), 6))
                for k, v in thresholds.items()
            },
            "by_fraud_type_test_at_f1": (
                by_fraud_type(y["test"], p_test, ftype["test"], thresholds["f1"])
                if thresholds["f1"] is not None
                else None
            ),
            "test_reliability": reliability_curve(y["test"], p_test),
            **(extra or {}),
        }
        models[name] = entry

    # ---------------- tabular baselines on account aggregates ----------------
    X = {
        s: acc_feat.loc[acct[s]["account_id"], ACCOUNT_FEATURES].to_numpy(dtype=float)
        for s in SPLITS
    }
    x_scaler = StandardScaler().fit(X["train"])
    logit = LogisticRegression(max_iter=2000, random_state=SEED)
    logit.fit(x_scaler.transform(X["train"]), y["train"])
    add_model(
        "logistic_regression",
        logit.predict_proba(x_scaler.transform(X["val"]))[:, 1],
        logit.predict_proba(x_scaler.transform(X["test"]))[:, 1],
        {"features": len(ACCOUNT_FEATURES), "model": "LogisticRegression (l2 default, no class weight)"},
    )
    gbm = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=3, random_state=SEED,
        early_stopping=False,
    )
    gbm.fit(X["train"], y["train"])
    add_model(
        "hist_gradient_boosting",
        gbm.predict_proba(X["val"])[:, 1],
        gbm.predict_proba(X["test"])[:, 1],
        {"features": len(ACCOUNT_FEATURES), "model": "HistGradientBoostingClassifier(200 iters, lr .05, depth 3)"},
    )

    # ---------------- PyTorch sequence models ----------------
    cards = [len(vocab[c]) + 1 for c in CATEGORICAL_COLS]

    def torch_model(kind: str):
        torch.manual_seed(SEED)
        if kind == "gru":
            return GRUClassifier(
                len(RAW_EVENT_FEATURES), cards, emb_dim=4, hidden=32, dropout=0.1
            )
        return TransformerClassifier(
            len(RAW_EVENT_FEATURES), cards, emb_dim=4, d_model=32, nhead=4,
            dim_feedforward=64, max_len=max_len, dropout=0.1,
        )

    trained: dict[str, torch.nn.Module] = {}
    ARTIFACTS.mkdir(exist_ok=True)
    for kind, name in (("gru", "torch_gru"), ("transformer", "torch_transformer")):
        model = torch_model(kind)
        t0 = time.perf_counter()
        info = train_model(
            model, seqs["train"], seqs["val"], seed=SEED, epochs=EPOCHS,
            batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
            patience=PATIENCE, threads=THREADS,
        )
        train_seconds = time.perf_counter() - t0
        p_val = predict(model, seqs["val"])
        p_test = predict(model, seqs["test"])
        trained[kind] = model

        t1 = time.perf_counter()
        _ = predict(model, seqs["test"])
        infer_ms = (time.perf_counter() - t1) * 1000.0

        script_info = {"exported": False, "path": None, "error": None}
        try:
            model.eval()
            example = (
                torch.from_numpy(seqs["test"]["x_num"][:2]),
                torch.from_numpy(seqs["test"]["x_cat"][:2]),
                torch.from_numpy(seqs["test"]["lengths"][:2]),
            )
            with torch.no_grad():
                traced = torch.jit.trace(model, example)
            path = ARTIFACTS / f"{kind}_torchscript.pt"
            traced.save(str(path))
            script_info = {"exported": True, "path": str(path.relative_to(ROOT)), "error": None}
        except Exception as exc:  # export is optional; never hide it silently
            script_info["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"

        add_model(
            name, p_val, p_test,
            {
                "model": (
                    "GRUClassifier(emb 4, hidden 32, dropout .1)"
                    if kind == "gru"
                    else "TransformerClassifier(d_model 32, nhead 4, ff 64, 1 layer, learned pos)"
                ),
                "training": {
                    "epochs_max": EPOCHS,
                    "best_epoch": info["best_epoch"],
                    "epochs_run": info["epochs_run"],
                    "best_val_pr_auc": info["best_val_pr_auc"],
                    "n_parameters": info["n_parameters"],
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "loss": "BCEWithLogitsLoss (unweighted)",
                    "early_stopping": f"val PR-AUC, patience {PATIENCE}",
                    "train_seconds": round(train_seconds, 2),
                    "torch_threads": THREADS,
                    "history": info["history"],
                },
                "inference": {
                    "test_accounts": int(len(y["test"])),
                    "test_set_ms": round(infer_ms, 3),
                    "us_per_account": round(infer_ms * 1000.0 / len(y["test"]), 2),
                },
                "torchscript": script_info,
            },
        )

    # ---------------- selection + summaries ----------------
    best_name = max(models, key=lambda n: models[n]["val"]["pr_auc"])
    best = models[best_name]

    preprocessor = {
        "model": "torch_gru",
        "torchscript": "artifacts/gru_torchscript.pt",
        "torchscript_exported": models["torch_gru"]["torchscript"]["exported"],
        "features": {"numeric": RAW_EVENT_FEATURES, "categorical": CATEGORICAL_COLS},
        "vocab": vocab,
        "scaler": scaler,
        "max_len": max_len,
        "thresholds": models["torch_gru"]["thresholds"],
        "notes": "vocab/scaler fitted on train split only; thresholds chosen on validation",
    }
    PREPROCESSOR.write_text(json.dumps(preprocessor, indent=2) + "\n")

    split_info = {}
    for s in SPLITS:
        a = acct[s]
        split_info[s] = {
            "accounts": int(len(a)),
            "events": int(seqs[s]["lengths"].sum()),
            "fraud": int(y[s].sum()),
            "fraud_rate": round(float(y[s].mean()), 4),
            "fraud_types": a["fraud_type"].value_counts().to_dict(),
            "month": str(a["month"].iloc[0]),
        }

    results = {
        "config": {
            "seed": SEED,
            "split_protocol": "account- and time-disjoint windows: train 2026-09, val 2026-10, test 2026-11",
            "thresholds": "selected on validation only: F1-optimal, >=95% precision floor, 10%-capacity cut",
            "capacity_fraction": CAPACITY_FRACTION,
            "precision_floor": PRECISION_FLOOR,
            "model_selection": "max validation PR-AUC (chosen before reading test)",
            "torch": {
                "epochs_max": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "patience": PATIENCE,
                "loss": "BCEWithLogitsLoss (unweighted, for calibrated probabilities)",
                "threads": THREADS,
                "version": torch.__version__,
            },
            "feature_leakage_rule": (
                "event t uses only strictly earlier events for prior_* / amount_vs_prior / "
                "secs_since_prev / prior_events_24h; scaler and vocab fitted on train split only"
            ),
        },
        "dataset": {
            "accounts": int(len(accounts)),
            "events": int(len(events)),
            "fraud_accounts": int(accounts["compromised"].sum()),
            "fraud_rate": round(float(accounts["compromised"].mean()), 4),
            "fraud_types": accounts["fraud_type"].value_counts().to_dict(),
            "event_numeric_features": RAW_EVENT_FEATURES,
            "event_categorical_features": CATEGORICAL_COLS,
            "account_aggregate_features": ACCOUNT_FEATURES,
            "max_sequence_length": max_len,
            "vocab_sizes": {c: len(vocab[c]) for c in CATEGORICAL_COLS},
        },
        "split": split_info,
        "models": models,
        "model_selection": {
            "criterion": "max validation PR-AUC",
            "chosen": best_name,
            "val_pr_auc": best["val"]["pr_auc"],
            "test_pr_auc": best["test"]["pr_auc"],
            "test_roc_auc": best["test"]["roc_auc"],
        },
        "serving": {
            "torchscript": "artifacts/gru_torchscript.pt",
            "preprocessor": "artifacts/preprocessor.json",
            "api": "src.api:app POST /score",
            "note": "serves the TorchScript GRU with train-fitted scaler/vocab and validation thresholds",
        },
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    print(f"wrote {OUT}")
    for s in SPLITS:
        si = split_info[s]
        print(f"  {s}: {si['accounts']} accounts ({si['events']} events), fraud {si['fraud']} ({si['fraud_rate']:.3f}) {si['month']}")
    print(f"  {'model':24s} {'val PR-AUC':>10s} {'test PR-AUC':>11s} {'test ROC-AUC':>12s} {'Brier':>7s} {'ECE':>6s} {'R@95P':>7s} {'alert@10%':>9s}")
    for name, m in models.items():
        t = m["test"]
        r95 = t["precision_floor"]["recall"] if t.get("precision_floor") else None
        ap = t["capacity"]["alert_rate"] if t.get("capacity") else None
        print(
            f"  {name:24s} {m['val']['pr_auc']:10.4f} {t['pr_auc']:11.4f} {t['roc_auc']:12.4f} "
            f"{t['brier']:7.4f} {t['ece']:6.4f} {('-' if r95 is None else f'{r95:.3f}'):>7s} "
            f"{('-' if ap is None else f'{ap:.3f}'):>9s}"
        )
    print(f"  selected: {best_name}")
    for kind in ("gru", "transformer"):
        nm = "torch_gru" if kind == "gru" else "torch_transformer"
        tr = models[nm]["training"]
        print(
            f"  {nm}: best epoch {tr['best_epoch']}/{tr['epochs_run']}, params {tr['n_parameters']}, "
            f"train {tr['train_seconds']}s, torchscript {models[nm]['torchscript']['exported']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""results.json schema, split protocol, metric invariants and artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.features import CATEGORICAL_COLS, RAW_EVENT_FEATURES
from src.torch_models import GRUClassifier, TransformerClassifier

ROOT = Path(__file__).resolve().parent.parent


def _res():
    return json.loads((ROOT / "results.json").read_text())


def _accounts():
    return pd.read_csv(ROOT / "data" / "accounts.csv")


def _events():
    return pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["timestamp"])


def test_dataset_and_split_protocol():
    r = _res()
    acc = _accounts()
    ev = _events()
    d = r["dataset"]
    assert d["accounts"] == len(acc) == 2000
    assert d["events"] == len(ev)
    assert d["fraud_accounts"] == int(acc["compromised"].sum())
    assert d["fraud_rate"] == pytest.approx(round(float(acc["compromised"].mean()), 4))
    assert d["fraud_types"] == acc["fraud_type"].value_counts().to_dict()
    assert d["max_sequence_length"] == int(acc["n_events"].max())
    assert d["event_numeric_features"] == RAW_EVENT_FEATURES
    assert d["event_categorical_features"] == CATEGORICAL_COLS

    # account-disjoint
    ids = {s: set(acc.loc[acc["split"] == s, "account_id"]) for s in ("train", "val", "test")}
    assert all(ids[a].isdisjoint(ids[b]) for a in ids for b in ids if a < b)
    counts = acc["split"].value_counts().to_dict()
    assert counts == {"train": 1400, "val": 300, "test": 300}
    assert all(int(acc.loc[acc["split"] == s, "account_id"].isin(ev["account_id"]).sum()) == len(ids[s]) for s in ids)
    assert set(ev["account_id"]) == set(acc["account_id"])

    # time-disjoint monthly windows, in order
    limits = {
        s: (ev.loc[ev["account_id"].isin(ids[s]), "timestamp"].min(),
            ev.loc[ev["account_id"].isin(ids[s]), "timestamp"].max())
        for s in ids
    }
    assert limits["train"][1] < limits["val"][0] < limits["val"][1] < limits["test"][0]
    months = acc.groupby("split")["month"].first().to_dict()
    assert months == {"train": "2026-09", "val": "2026-10", "test": "2026-11"}

    # split totals agree with results
    for s in ("train", "val", "test"):
        si = r["split"][s]
        sub = acc[acc["split"] == s]
        assert si["accounts"] == len(sub)
        assert si["events"] == int(sub["n_events"].sum())
        assert si["fraud"] == int(sub["compromised"].sum())
        assert si["fraud_rate"] == pytest.approx(round(float(sub["compromised"].mean()), 4))
        assert si["fraud_types"] == sub["fraud_type"].value_counts().to_dict()


def test_every_model_block_has_consistent_test_metrics():
    r = _res()
    acc = _accounts()
    test = acc[acc["split"] == "test"]
    n_test = len(test)
    fraud_test = int(test["compromised"].sum())
    assert fraud_test == r["split"]["test"]["fraud"]
    assert set(r["models"]) == {
        "logistic_regression", "hist_gradient_boosting", "torch_gru", "torch_transformer",
    }
    for name, m in r["models"].items():
        assert 0.0 <= m["val"]["roc_auc"] <= 1.0
        assert 0.0 <= m["val"]["pr_auc"] <= 1.0
        t = m["test"]
        assert 0.0 <= t["roc_auc"] <= 1.0
        assert 0.0 <= t["pr_auc"] <= 1.0
        assert 0.0 <= t["brier"] <= 1.0
        assert 0.0 <= t["ece"] <= 1.0
        # F1-optimal validation threshold is always defined
        f1 = t["f1"]
        assert f1["tp"] + f1["fn"] == fraud_test
        assert f1["tn"] + f1["fp"] == n_test - fraud_test
        assert f1["alerts"] == f1["tp"] + f1["fp"]
        assert f1["alert_rate"] == pytest.approx(f1["alerts"] / n_test, abs=1e-4)
        if f1["tp"] + f1["fp"]:
            assert f1["precision"] == pytest.approx(f1["tp"] / (f1["tp"] + f1["fp"]), abs=1e-3)
        assert t["capacity"] is not None
        assert t["capacity"]["alerts"] == t["capacity"]["tp"] + t["capacity"]["fp"]
        assert t["capacity"]["alert_rate"] == pytest.approx(
            t["capacity"]["alerts"] / n_test, abs=1e-4
        )
        assert t["capacity"]["capacity_fraction_val"] == 0.10
        assert t["precision_floor_target"] == 0.95
        # by-fraud-type counts partition the test frauds
        bt = m["by_fraud_type_test_at_f1"]
        assert bt["ato"]["n"] + bt["card_testing"]["n"] == fraud_test
        assert bt["none_n"] == n_test - fraud_test
        for k in ("ato", "card_testing"):
            assert 0 <= bt[k]["flagged"] <= bt[k]["n"]
        assert len(m["test_reliability"]) >= 1
        assert all(0.0 <= b["observed_rate"] <= 1.0 for b in m["test_reliability"])


def test_model_selection_uses_validation_pr_auc():
    r = _res()
    val_aucs = {n: m["val"]["pr_auc"] for n, m in r["models"].items()}
    chosen = max(val_aucs, key=val_aucs.get)
    sel = r["model_selection"]
    assert sel["chosen"] == chosen == "torch_gru"
    assert sel["criterion"] == "max validation PR-AUC"
    assert sel["val_pr_auc"] == r["models"][chosen]["val"]["pr_auc"]
    assert sel["test_pr_auc"] == r["models"][chosen]["test"]["pr_auc"]
    assert sel["test_roc_auc"] == r["models"][chosen]["test"]["roc_auc"]


def test_sequence_models_beat_tabular_baselines_on_pr_auc():
    m = _res()["models"]
    best_base = max(m["logistic_regression"]["test"]["pr_auc"], m["hist_gradient_boosting"]["test"]["pr_auc"])
    assert m["torch_gru"]["test"]["pr_auc"] > best_base
    assert m["torch_transformer"]["test"]["pr_auc"] > best_base
    # chosen model holds the 95% precision floor out of time; HGB drifts badly
    assert m["torch_gru"]["test"]["precision_floor"]["precision"] >= 0.95
    assert m["hist_gradient_boosting"]["test"]["precision_floor"]["precision"] < 0.90
    # ATO is the failure mode for tabular baselines, card testing is easier for them
    for name in ("logistic_regression", "hist_gradient_boosting"):
        bt = m[name]["by_fraud_type_test_at_f1"]
        assert bt["ato"]["recall"] < 0.55
        assert bt["card_testing"]["recall"] > bt["ato"]["recall"]
    assert m["torch_gru"]["by_fraud_type_test_at_f1"]["ato"]["recall"] > 0.75


def test_torch_training_records_and_torchscript_artifacts():
    r = _res()
    d = r["dataset"]
    cards = [d["vocab_sizes"][c] + 1 for c in CATEGORICAL_COLS]
    n_num = len(RAW_EVENT_FEATURES)
    expected_params = {
        "torch_gru": sum(
            p.numel() for p in GRUClassifier(n_num, cards, emb_dim=4, hidden=32, dropout=0.1).parameters()
        ),
        "torch_transformer": sum(
            p.numel()
            for p in TransformerClassifier(
                n_num, cards, emb_dim=4, d_model=32, nhead=4, dim_feedforward=64,
                max_len=d["max_sequence_length"], dropout=0.1,
            ).parameters()
        ),
    }
    for name, n_params in expected_params.items():
        tr = r["models"][name]["training"]
        assert tr["n_parameters"] == n_params > 0
        assert 1 <= tr["best_epoch"] <= tr["epochs_run"] <= tr["epochs_max"] == 25
        assert tr["loss"].startswith("BCEWithLogitsLoss")
        assert tr["early_stopping"].startswith("val PR-AUC")
        assert len(tr["history"]) == tr["epochs_run"]
        assert all(np.isfinite(h["train_loss"]) for h in tr["history"])
        ts = r["models"][name]["torchscript"]
        assert ts["exported"] is True
        path = ROOT / ts["path"]
        assert path.exists() and path.stat().st_size > 0
        loaded = torch.jit.load(str(path))
        assert loaded is not None
        inf = r["models"][name]["inference"]
        assert inf["test_accounts"] == 300 and inf["test_set_ms"] >= 0 and inf["us_per_account"] > 0

    # early stopping actually used on the small model
    assert r["models"]["torch_gru"]["training"]["best_epoch"] < 25

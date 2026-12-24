"""Feature leakage discipline, aggregation maths and tensor building."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    ACCOUNT_FEATURES,
    RAW_EVENT_FEATURES,
    account_features,
    build_sequences,
    compute_event_features,
    fit_event_scaler,
    fit_vocab,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tables():
    accounts = pd.read_csv(ROOT / "data" / "accounts.csv")
    events = pd.read_csv(ROOT / "data" / "events.csv")
    return accounts, events


@pytest.fixture(scope="module")
def feats(tables):
    accounts, events = tables
    return compute_event_features(events, accounts)


def test_first_event_has_no_prior_information(feats):
    first = feats.groupby("account_id", sort=False).head(1)
    assert (first["prior_n"] == 0).all()
    assert (first["prior_amount_mean_log"] == 0).all()
    assert (first["amount_vs_prior"] == 0).all()
    assert (first["prior_foreign_rate"] == 0).all()
    assert (first["prior_declined_rate"] == 0).all()
    assert (first["prior_new_device_rate"] == 0).all()
    assert (first["secs_since_prev_log"] == 0).all()
    assert (first["prior_events_24h"] == 0).all()


def test_mutating_future_events_does_not_change_past_or_prior_columns(tables, feats):
    accounts, events = tables
    aid = accounts.loc[accounts["n_events"] >= 12, "account_id"].iloc[0]
    acc_events = events[events["account_id"] == aid].sort_values(["timestamp", "event_id"])
    base = feats[feats["account_id"] == aid].reset_index(drop=True)
    n = len(base)
    cut = n - 3

    mutated_events = events.copy()
    mask = mutated_events["event_id"].isin(acc_events["event_id"].iloc[cut:])
    mutated_events.loc[mask, "amount_usd"] = mutated_events.loc[mask, "amount_usd"] * 50.0
    mutated_events.loc[mask, "is_declined"] = 1 - mutated_events.loc[mask, "is_declined"]
    mutated_events.loc[mask, "is_new_device"] = 1 - mutated_events.loc[mask, "is_new_device"]
    mutated_events.loc[mask, "country"] = "ZZ"
    mutated_events.loc[mask, "category"] = "gaming"
    mutated_events.loc[mask, "channel"] = "online"

    after = compute_event_features(mutated_events, accounts)
    after = after[after["account_id"] == aid].reset_index(drop=True)

    # rows strictly before the mutated block are identical across every feature
    for col in RAW_EVENT_FEATURES:
        assert np.allclose(base.loc[: cut - 1, col], after.loc[: cut - 1, col], atol=1e-9), col

    # the first mutated row still has prior-only columns from the unchanged past
    prior_only = [
        "prior_n_log", "prior_amount_mean_log", "prior_foreign_rate",
        "prior_declined_rate", "prior_new_device_rate", "secs_since_prev_log",
        "prior_events_24h_log",
    ]
    for col in prior_only:
        assert base.loc[cut, col] == pytest.approx(after.loc[cut, col], abs=1e-9), col
    # but its own current-event columns do change
    assert not np.allclose(base.loc[cut:, "amount_log"], after.loc[cut:, "amount_log"])
    assert not np.allclose(base.loc[cut:, "is_declined"], after.loc[cut:, "is_declined"])


def test_prior_events_24h_counts_strictly_earlier_only():
    hours = ["2026-09-01T10:00:00", "2026-09-01T11:00:00", "2026-09-01T12:00:00", "2026-09-01T13:00:00"]
    events = pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(4)],
            "account_id": "X1",
            "timestamp": hours,
            "amount_usd": [10.0, 20.0, 30.0, 40.0],
            "channel": "online",
            "category": "digital",
            "country": "US",
            "device_id": "D1",
            "is_new_device": 0,
            "is_declined": 0,
        }
    )
    acc = pd.DataFrame(
        {"account_id": ["X1"], "home_country": ["US"], "split": ["train"], "compromised": [0], "fraud_type": ["none"]}
    )
    f = compute_event_features(events, acc)
    assert f["prior_events_24h"].tolist() == [0, 1, 2, 3]
    assert np.allclose(f["prior_n"].tolist(), [0, 1, 2, 3])
    assert np.allclose(f["prior_amount_mean_log"].iloc[1], np.log1p(10.0))


def test_account_features_maths(feats):
    agg = account_features(feats)
    assert list(agg.columns) == ACCOUNT_FEATURES
    aid = agg.index[0]
    grp = feats[feats["account_id"] == aid]
    assert agg.loc[aid, "n_events_log"] == pytest.approx(np.log1p(len(grp)))
    assert agg.loc[aid, "mean_amount_log"] == pytest.approx(grp["amount_log"].mean())
    assert agg.loc[aid, "foreign_rate"] == pytest.approx(grp["is_foreign"].mean())
    assert agg.loc[aid, "declined_rate"] == pytest.approx(grp["is_declined"].mean())
    assert agg.loc[aid, "night_rate"] == pytest.approx(grp["is_night"].mean())
    assert agg.loc[aid, "n_categories"] == grp["category"].nunique()
    amounts = grp["amount_log"].to_numpy()
    assert agg.loc[aid, "early_late_amount_gap"] == pytest.approx(
        amounts[-5:].mean() - amounts[:5].mean()
    )


def test_build_sequences_padding_vocab_and_train_only_scaler(tables, feats):
    accounts, events = tables
    accounts = accounts.copy()
    accounts["split"] = "train"  # use all rows so every account appears in one split
    vocab = fit_vocab(feats[feats["split"] == "train"])
    scaler = fit_event_scaler(feats[feats["split"] == "train"])
    max_len = int(accounts["n_events"].max())
    seq = build_sequences(accounts, feats, "train", scaler, vocab, max_len)
    n = len(accounts)
    assert seq["x_num"].shape == (n, max_len, len(RAW_EVENT_FEATURES))
    assert seq["x_cat"].shape == (n, max_len, 2)
    assert seq["lengths"].tolist() == accounts["n_events"].tolist()
    assert seq["account_ids"] == accounts["account_id"].tolist()
    # padding positions are zero
    i = int(np.argmin(seq["lengths"]))
    L = int(seq["lengths"][i])
    assert L < max_len
    assert np.all(seq["x_num"][i, L:] == 0)
    assert np.all(seq["x_cat"][i, L:] == 0)
    assert seq["y"].tolist() == accounts["compromised"].astype(float).tolist()
    # scaler is fitted on train-split event rows only
    train_rows = feats[feats["split"] == "train"]
    assert scaler["mean"]["amount_log"] == pytest.approx(float(train_rows["amount_log"].mean()))
    first = feats[feats["account_id"] == accounts["account_id"].iloc[0]].iloc[0]
    expected = (first["prior_n_log"] - scaler["mean"]["prior_n_log"]) / scaler["std"]["prior_n_log"]
    assert seq["x_num"][0, 0, 0] == pytest.approx(float(expected), abs=1e-4)
    # unseen category maps to 0 (unknown embedding); seen categories keep their ids
    vocab_missing = {"channel": {k: v for k, v in vocab["channel"].items() if k != "online"},
                     "category": vocab["category"]}
    seq2 = build_sequences(accounts, feats, "train", scaler, vocab_missing, max_len)
    online_id = vocab["channel"]["online"]
    online_mask = seq["x_cat"][:, :, 0] == online_id
    assert online_mask.any()
    assert np.all(seq2["x_cat"][:, :, 0][online_mask] == 0)
    assert np.all(seq2["x_cat"][:, :, 0][~online_mask] == seq["x_cat"][:, :, 0][~online_mask])


def test_no_cross_account_contamination(tables, feats):
    accounts, events = tables
    target = accounts["account_id"].iloc[0]
    other = accounts["account_id"].iloc[1]
    base = feats[feats["account_id"] == target].reset_index(drop=True)

    mutated = events.copy()
    m = mutated["account_id"] == other
    mutated.loc[m, "amount_usd"] *= 1000.0
    mutated.loc[m, "is_declined"] = 1
    after = compute_event_features(mutated, accounts)
    after = after[after["account_id"] == target].reset_index(drop=True)
    for col in RAW_EVENT_FEATURES:
        assert np.allclose(base[col], after[col], atol=1e-9), col

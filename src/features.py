"""Causal sequence features, account-level aggregates, and tensor building.

Leakage discipline
------------------
Within an account, every `prior_*` / `amount_vs_prior` / `secs_since_prev` /
`prior_events_24h` value at event t uses strictly events < t. Nothing at event
t looks forward in the account's sequence. Scaler statistics and categorical
vocabularies are fitted on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 15 numeric inputs per event
RAW_EVENT_FEATURES = [
    "prior_n_log",
    "prior_amount_mean_log",
    "amount_vs_prior",
    "prior_foreign_rate",
    "prior_declined_rate",
    "prior_new_device_rate",
    "secs_since_prev_log",
    "prior_events_24h_log",
    "amount_log",
    "hour_sin",
    "hour_cos",
    "is_night",
    "is_new_device",
    "is_declined",
    "is_foreign",
]

# 15 account-level aggregate inputs for the tabular baselines
ACCOUNT_FEATURES = [
    "n_events_log",
    "mean_amount_log",
    "max_amount_log",
    "mean_amount_vs_prior",
    "max_amount_vs_prior",
    "foreign_rate",
    "declined_rate",
    "new_device_rate",
    "night_rate",
    "online_share",
    "mobile_share",
    "n_categories",
    "min_gap_log",
    "max_events_24h_log",
    "early_late_amount_gap",
]

CATEGORICAL_COLS = ["channel", "category"]


def compute_event_features(events: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """Add causal per-event features. Output sorted by (account_id, timestamp)."""
    df = events.merge(
        accounts[["account_id", "home_country", "split", "compromised", "fraud_type"]],
        on="account_id", how="left", validate="many_to_one",
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["account_id", "timestamp", "event_id"]).reset_index(drop=True)

    df["amount_log"] = np.log1p(df["amount_usd"].astype(float))
    hour = (
        df["timestamp"].dt.hour
        + df["timestamp"].dt.minute / 60.0
        + df["timestamp"].dt.second / 3600.0
    )
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["is_night"] = ((hour >= 22) | (hour < 6)).astype(float)
    df["is_foreign"] = (df["country"] != df["home_country"]).astype(float)
    df["is_new_device"] = df["is_new_device"].astype(float)
    df["is_declined"] = df["is_declined"].astype(float)

    g = df.groupby("account_id", sort=False)
    df["prior_n"] = g.cumcount().astype(float)
    n_safe = df["prior_n"].replace(0, np.nan)

    prior_sum = g["amount_log"].cumsum() - df["amount_log"]
    df["prior_amount_mean_log"] = (prior_sum / n_safe).fillna(0.0)
    df["amount_vs_prior"] = np.where(
        df["prior_n"] > 0, df["amount_log"] - df["prior_amount_mean_log"], 0.0
    )
    for col, out in [
        ("is_foreign", "prior_foreign_rate"),
        ("is_declined", "prior_declined_rate"),
        ("is_new_device", "prior_new_device_rate"),
    ]:
        df[out] = ((g[col].cumsum() - df[col]) / n_safe).fillna(0.0)

    df["_secs_prev"] = g["timestamp"].diff().dt.total_seconds()
    df["secs_since_prev_log"] = np.log1p(df["_secs_prev"].fillna(0.0).clip(lower=0))
    df["prior_n_log"] = np.log1p(df["prior_n"])

    # count of strictly prior events within 24h (searchsorted per account)
    secs = (df["timestamp"].astype("int64") // 10**9).to_numpy()
    prior24 = np.zeros(len(df), dtype=float)
    for pos_idx in g.indices.values():
        times = secs[pos_idx]
        left = np.searchsorted(times, times - 86_400, side="left")
        prior24[pos_idx] = np.arange(len(times)) - left
    df["prior_events_24h"] = prior24
    df["prior_events_24h_log"] = np.log1p(prior24)
    return df


def account_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each account's causal event features for tabular baselines."""
    rows = []
    for aid, grp in feat.groupby("account_id", sort=False):
        amounts = grp["amount_log"].to_numpy(dtype=float)
        ls = min(5, len(amounts))
        gaps = grp["_secs_prev"].dropna().to_numpy(dtype=float)
        rows.append(
            {
                "account_id": aid,
                "n_events_log": np.log1p(len(grp)),
                "mean_amount_log": float(amounts.mean()),
                "max_amount_log": float(amounts.max()),
                "mean_amount_vs_prior": float(grp["amount_vs_prior"].mean()),
                "max_amount_vs_prior": float(grp["amount_vs_prior"].max()),
                "foreign_rate": float(grp["is_foreign"].mean()),
                "declined_rate": float(grp["is_declined"].mean()),
                "new_device_rate": float(grp["is_new_device"].mean()),
                "night_rate": float(grp["is_night"].mean()),
                "online_share": float((grp["channel"] == "online").mean()),
                "mobile_share": float((grp["channel"] == "mobile").mean()),
                "n_categories": float(grp["category"].nunique()),
                "min_gap_log": float(np.log1p(gaps.min())) if len(gaps) else 0.0,
                "max_events_24h_log": float(np.log1p(grp["prior_events_24h"].max())),
                "early_late_amount_gap": float(amounts[-ls:].mean() - amounts[:ls].mean()),
            }
        )
    return pd.DataFrame(rows).set_index("account_id")


def fit_vocab(train_events: pd.DataFrame) -> dict:
    """Categorical vocabularies from training rows; index 0 is reserved for unseen."""
    return {
        col: {v: i + 1 for i, v in enumerate(sorted(train_events[col].unique()))}
        for col in CATEGORICAL_COLS
    }


def fit_event_scaler(train_feat: pd.DataFrame) -> dict:
    mean = train_feat[RAW_EVENT_FEATURES].mean().astype(float)
    std = train_feat[RAW_EVENT_FEATURES].std(ddof=0).astype(float).replace(0.0, 1.0)
    return {"mean": mean.to_dict(), "std": std.to_dict()}


def build_sequences(
    accounts: pd.DataFrame,
    feat: pd.DataFrame,
    split: str,
    scaler: dict,
    vocab: dict,
    max_len: int,
) -> dict:
    """Pad each account's event sequence to max_len and build model tensors."""
    sub = accounts[accounts["split"] == split].reset_index(drop=True)
    mean = np.array([scaler["mean"][f] for f in RAW_EVENT_FEATURES], dtype=np.float32)
    std = np.array([scaler["std"][f] for f in RAW_EVENT_FEATURES], dtype=np.float32)
    n = len(sub)
    f_dim = len(RAW_EVENT_FEATURES)
    x_num = np.zeros((n, max_len, f_dim), dtype=np.float32)
    x_cat = np.zeros((n, max_len, len(CATEGORICAL_COLS)), dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    y = sub["compromised"].to_numpy(dtype=np.float32)

    by_account = feat.groupby("account_id", sort=False)
    for i, aid in enumerate(sub["account_id"]):
        grp = by_account.get_group(aid)
        L = min(len(grp), max_len)
        vals = (grp[RAW_EVENT_FEATURES].to_numpy(dtype=np.float32) - mean) / std
        x_num[i, :L] = vals[:L]
        for j, col in enumerate(CATEGORICAL_COLS):
            x_cat[i, :L, j] = [vocab[col].get(v, 0) for v in grp[col].iloc[:L]]
        lengths[i] = L

    return {
        "x_num": x_num,
        "x_cat": x_cat,
        "lengths": lengths,
        "y": y,
        "account_ids": sub["account_id"].tolist(),
    }

#!/usr/bin/env python3
"""Generate a synthetic payment-sequence fraud dataset (deterministic, seed 24).

2,000 accounts x ~30 payment events (~60k rows), split into three account- and
time-disjoint windows:
    train 2026-09 (1,400 accounts), val 2026-10 (300), test 2026-11 (300)
~10% of accounts are compromised, either account takeover (ATO) or card testing.
Legitimate accounts also travel, retry declined payments and add devices, and
fraud tails are short/noisy by design, so the classes overlap.

Outputs:
    data/accounts.csv  account_id, split, month, home_country, n_events,
                       compromised, fraud_type
    data/events.csv    event_id, account_id, timestamp, amount_usd, channel,
                       category, country, device_id, is_new_device, is_declined

    python3 scripts/generate_data.py
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 24

SPLITS = [
    # split, n_accounts, start, fraud_rate
    ("train", 1400, datetime(2026, 9, 1), 0.100),
    ("val", 300, datetime(2026, 10, 1), 0.105),
    ("test", 300, datetime(2026, 11, 1), 0.110),
]
COUNTRY = ["US", "GB", "DE", "NL", "SG", "AE", "FR", "CA"]
CATEGORY = ["grocery", "utilities", "digital", "travel", "electronics", "gaming"]
CATEGORY_P = [0.30, 0.20, 0.15, 0.10, 0.10, 0.15]
CHANNEL = ["card_present", "online", "mobile"]
CHANNEL_P = [0.50, 0.35, 0.15]
ATO_CAT = ["electronics", "digital", "travel", "gaming"]
ATO_CAT_P = [0.35, 0.30, 0.20, 0.15]
CT_CAT = ["digital", "gaming", "utilities", "electronics"]
CT_CAT_P = [0.50, 0.30, 0.10, 0.10]
DAY = 86400.0


def _pick(rng, options, probs):
    return options[int(rng.choice(len(options), p=probs))]


def _normal_event(rng, home, base_dev, aid):
    return {
        "amount": float(np.clip(rng.lognormal(3.8, 0.9), 1, 8000)),
        "channel": _pick(rng, CHANNEL, CHANNEL_P),
        "category": _pick(rng, CATEGORY, CATEGORY_P),
        "country": home if rng.random() < 0.90 else COUNTRY[int(rng.integers(len(COUNTRY)))],
        "device": base_dev if rng.random() < 0.92 else f"D{aid}-{int(rng.integers(1, 4))}",
        "new": int(rng.random() < 0.08),
        "declined": int(rng.random() < 0.06),
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    accounts = []
    events = []
    aid = 0
    eid = 0
    for split, n_acc, base, fraud_rate in SPLITS:
        for _ in range(n_acc):
            aid += 1
            account_id = f"A{aid:05d}"
            home = COUNTRY[int(rng.integers(len(COUNTRY)))]
            compromised = int(rng.random() < fraud_rate)
            fraud_type = ("ato" if rng.random() < 0.55 else "card_testing") if compromised else "none"
            base_dev = f"D{aid}-0"

            if fraud_type == "ato":
                n0 = int(rng.integers(15, 41))
                n1 = int(rng.integers(2, 9))
            elif fraud_type == "card_testing":
                n0 = int(rng.integers(15, 41))
                n1 = int(rng.integers(3, 11))
            else:
                n0 = int(rng.integers(18, 46))
                n1 = 0
            n_total = n0 + n1

            rows = []

            # ---------------- prefix: mostly normal behaviour ----------------
            prefix_times = np.sort(rng.uniform(0, DAY * 29.0 if n1 else DAY * 30.0, size=n0))
            for t in prefix_times:
                ev = _normal_event(rng, home, base_dev, aid)
                hour = int(np.clip(rng.normal(14.0, 4.5), 0, 23))
                ts = (base + timedelta(seconds=float(t))).replace(
                    hour=hour, minute=int(rng.integers(0, 60))
                )
                rows.append({"ts": ts, **ev})

            # legitimate travel / retry bursts in NON-fraud accounts (class overlap)
            if fraud_type == "none" and n0 >= 6:
                if rng.random() < 0.16:
                    k = int(rng.integers(3, 7))
                    start = int(rng.integers(0, n0 - k + 1))
                    for j in range(start, start + k):
                        rows[j]["country"] = COUNTRY[int(rng.integers(len(COUNTRY)))]
                        rows[j]["amount"] = float(np.clip(rng.lognormal(4.7, 0.7), 5, 8000))
                        rows[j]["channel"] = _pick(rng, ["online", "mobile"], [0.55, 0.45])
                        rows[j]["new"] = int(rng.random() < 0.55)
                        if rows[j]["new"]:
                            rows[j]["device"] = f"D{aid}-{int(rng.integers(1, 4))}"
                if rng.random() < 0.13:
                    k = int(rng.integers(2, 5))
                    start = int(rng.integers(0, n0 - k + 1))
                    for j in range(start, start + k):
                        rows[j]["amount"] = float(np.clip(rng.lognormal(2.8, 0.5), 0.5, 80))
                        rows[j]["channel"] = "online"
                        rows[j]["declined"] = 1
                        rows[j]["category"] = _pick(rng, CT_CAT, CT_CAT_P)

            # ---------------- fraud tail ----------------
            if fraud_type == "ato" and n1 > 0:
                subtle = rng.random() < 0.25
                start = base + timedelta(seconds=float(DAY * rng.uniform(21, 27)))
                offs = np.sort(rng.uniform(0, DAY * 3, size=n1))
                for off in offs:
                    ts = start + timedelta(seconds=float(off))
                    new_dev = int(rng.random() < (0.30 if subtle else 0.55))
                    rows.append(
                        {
                            "ts": ts,
                            "amount": float(np.clip(
                                rng.lognormal(4.3 if subtle else 4.9, 0.85), 5, 20000
                            )),
                            "channel": _pick(rng, ["online", "mobile", "card_present"], [0.50, 0.40, 0.10]),
                            "category": _pick(rng, ATO_CAT, ATO_CAT_P),
                            "country": home if rng.random() < (0.75 if subtle else 0.55)
                            else COUNTRY[int(rng.integers(len(COUNTRY)))],
                            "device": f"D{aid}-{int(rng.integers(1, 4))}" if new_dev else base_dev,
                            "new": new_dev,
                            "declined": int(rng.random() < (0.08 if subtle else 0.15)),
                        }
                    )
            elif fraud_type == "card_testing" and n1 > 0:
                burst = base + timedelta(seconds=float(DAY * rng.uniform(20, 29.6)))
                offs = np.clip(np.cumsum(rng.exponential(300.0, size=n1)), 0, 3 * 3600)
                for off in offs:
                    ts = burst + timedelta(seconds=float(off))
                    new_dev = int(rng.random() < 0.15)
                    rows.append(
                        {
                            "ts": ts,
                            "amount": float(np.clip(rng.lognormal(2.9, 0.6), 0.5, 200)),
                            "channel": _pick(rng, ["online", "mobile"], [0.70, 0.30]),
                            "category": _pick(rng, CT_CAT, CT_CAT_P),
                            "country": home if rng.random() < 0.94 else COUNTRY[int(rng.integers(len(COUNTRY)))],
                            "device": f"D{aid}-{int(rng.integers(1, 3))}" if new_dev else base_dev,
                            "new": new_dev,
                            "declined": int(rng.random() < 0.45),
                        }
                    )

            rows.sort(key=lambda r: r["ts"])
            for r in rows:
                eid += 1
                events.append(
                    {
                        "event_id": f"E{eid:06d}",
                        "account_id": account_id,
                        "timestamp": r["ts"].isoformat(timespec="seconds"),
                        "amount_usd": round(r["amount"], 2),
                        "channel": r["channel"],
                        "category": r["category"],
                        "country": r["country"],
                        "device_id": r["device"],
                        "is_new_device": int(r["new"]),
                        "is_declined": int(r["declined"]),
                    }
                )

            accounts.append(
                {
                    "account_id": account_id,
                    "split": split,
                    "month": base.strftime("%Y-%m"),
                    "home_country": home,
                    "n_events": len(rows),
                    "compromised": compromised,
                    "fraud_type": fraud_type,
                }
            )

    acc_df = pd.DataFrame(accounts)
    ev_df = pd.DataFrame(events)
    DATA.mkdir(parents=True, exist_ok=True)
    acc_df.to_csv(DATA / "accounts.csv", index=False)
    ev_df.to_csv(DATA / "events.csv", index=False)

    print(f"accounts {len(acc_df)}, events {len(ev_df)}")
    for split in ("train", "val", "test"):
        a = acc_df[acc_df["split"] == split]
        e = ev_df[ev_df["account_id"].isin(a["account_id"])]
        parts = a["fraud_type"].value_counts().to_dict()
        print(
            f"  {split}: {len(a)} accounts, {len(e)} events, fraud {a['compromised'].mean():.3f} "
            f"({int(a['compromised'].sum())}) {parts}, month {a['month'].iloc[0]}"
        )
    print(
        f"accounts.csv {(DATA/'accounts.csv').stat().st_size/1024:.1f} KB, "
        f"events.csv {(DATA/'events.csv').stat().st_size/1024:.1f} KB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

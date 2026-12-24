"""FastAPI /score: equivalence with training pipeline, validation, sane ordering."""
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from src.api import app
from src.features import build_sequences, compute_event_features

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


@pytest.fixture(scope="module")
def data():
    accounts = pd.read_csv(ROOT / "data" / "accounts.csv")
    events = pd.read_csv(ROOT / "data" / "events.csv")
    return accounts, events


def _payload(aid, accounts, events):
    row = accounts[accounts["account_id"] == aid].iloc[0]
    sub = events[events["account_id"] == aid].sort_values(["timestamp", "event_id"])
    items = [
        {
            "timestamp": str(r.timestamp),
            "amount_usd": float(r.amount_usd),
            "channel": str(r.channel),
            "category": str(r.category),
            "country": str(r.country),
            "device_id": str(r.device_id),
            "is_new_device": int(r.is_new_device),
            "is_declined": int(r.is_declined),
        }
        for r in sub.itertuples(index=False)
    ]
    return {"home_country": str(row.home_country), "events": items}


def _direct_score(aid, accounts, events):
    pre = json.loads((ROOT / "artifacts" / "preprocessor.json").read_text())
    row = accounts[accounts["account_id"] == aid].iloc[0]
    sub = events[events["account_id"] == aid].sort_values(["timestamp", "event_id"]).copy()
    acc1 = pd.DataFrame(
        [{
            "account_id": aid,
            "home_country": str(row.home_country),
            "split": "test",
            "compromised": 0,
            "fraud_type": "none",
        }]
    )
    feat = compute_event_features(sub, acc1)
    seq = build_sequences(acc1, feat, "test", pre["scaler"], pre["vocab"], pre["max_len"])
    model = torch.jit.load(str(ROOT / pre["torchscript"]))
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(seq["x_num"]),
            torch.from_numpy(seq["x_cat"]),
            torch.from_numpy(seq["lengths"]),
        )
    return float(torch.sigmoid(logits)[0])


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "torch_gru" in body["model"]
    assert body["max_len"] >= 10


def test_api_score_matches_direct_torchscript_pipeline(data):
    accounts, events = data
    fraud = accounts[(accounts["split"] == "test") & (accounts["compromised"] == 1)].iloc[0]
    payload = _payload(fraud["account_id"], accounts, events)
    resp = client.post("/score", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    direct = _direct_score(fraud["account_id"], accounts, events)
    assert body["score"] == pytest.approx(direct, abs=2e-4)
    assert body["n_events_scored"] == len(payload["events"])
    assert body["flagged_f1"] == (body["score"] >= body["thresholds"]["f1"])
    assert body["flagged_capacity10"] == (body["score"] >= body["thresholds"]["capacity"])


def test_scores_order_fraud_above_non_fraud_in_test_month(data):
    accounts, events = data
    test = accounts[accounts["split"] == "test"]
    fraud_ids = test[test["compromised"] == 1]["account_id"].head(6).tolist()
    clean_ids = test[test["compromised"] == 0]["account_id"].head(6).tolist()
    fraud_scores, clean_scores = [], []
    flagged = 0
    for aid in fraud_ids:
        r = client.post("/score", json=_payload(aid, accounts, events)).json()
        fraud_scores.append(r["score"])
        flagged += int(r["flagged_f1"])
    for aid in clean_ids:
        clean_scores.append(client.post("/score", json=_payload(aid, accounts, events)).json()["score"])
    assert sum(fraud_scores) / len(fraud_scores) > sum(clean_scores) / len(clean_scores)
    assert flagged >= 1


def test_validation_rejects_bad_payloads(data):
    accounts, events = data
    aid = accounts[accounts["account_id"] == events["account_id"].iloc[0]]["account_id"].iloc[0]
    payload = _payload(aid, accounts, events)
    assert client.post("/score", json={"home_country": "US", "events": []}).status_code == 422
    assert client.post("/score", json={"events": payload["events"]}).status_code == 422
    # too many events (model max_len is 48 for this dataset)
    pre = json.loads((ROOT / "artifacts" / "preprocessor.json").read_text())
    too_many = payload["events"] + payload["events"] * 5
    assert len(too_many) > pre["max_len"]
    assert client.post("/score", json={"home_country": "US", "events": too_many}).status_code == 422
    bad = {"home_country": "US", "events": [{**payload["events"][0], "timestamp": "not-a-date"}]}
    assert client.post("/score", json=bad).status_code == 422
    bad_amount = {"home_country": "US", "events": [{**payload["events"][0], "amount_usd": -5}]}
    assert client.post("/score", json=bad_amount).status_code == 422

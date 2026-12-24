"""FastAPI scoring API for the TorchScript GRU sequence model.

    uvicorn src.api:app --port 8000
    POST /score  {"home_country": "US", "events": [{"timestamp": "...", ...}]}

Serves the GRU chosen on validation PR-AUC. Preprocessing (scaler, vocab,
max length, thresholds) is the committed train-fitted preprocessor.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import build_sequences, compute_event_features

ROOT = Path(__file__).resolve().parent.parent
PRE = json.loads((ROOT / "artifacts" / "preprocessor.json").read_text())
if not PRE.get("torchscript_exported"):
    raise RuntimeError("GRU TorchScript artifact missing; run python -m src.train_all")
_MODEL = torch.jit.load(str(ROOT / PRE["torchscript"]))
_MODEL.eval()
MAX_LEN = int(PRE["max_len"])


class Event(BaseModel):
    timestamp: str
    amount_usd: float = Field(..., ge=0, le=1_000_000)
    channel: str
    category: str
    country: str
    device_id: str = "D0"
    is_new_device: int = Field(0, ge=0, le=1)
    is_declined: int = Field(0, ge=0, le=1)


class ScoreRequest(BaseModel):
    home_country: str = Field(..., min_length=2, max_length=2)
    events: list[Event] = Field(..., min_length=1)


app = FastAPI(title="torch-fraud-sequence", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": "torch_gru (TorchScript)", "max_len": MAX_LEN}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    if len(req.events) > MAX_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"at most {MAX_LEN} events per account sequence (model max_len)",
        )
    ev = pd.DataFrame([e.model_dump() for e in req.events])
    ev.insert(0, "event_id", [f"E{i}" for i in range(len(ev))])
    ev["account_id"] = "A00001"
    acc = pd.DataFrame(
        [
            {
                "account_id": "A00001",
                "home_country": req.home_country,
                "split": "test",
                "compromised": 0,
                "fraud_type": "none",
            }
        ]
    )
    try:
        feat = compute_event_features(ev, acc)
        seq = build_sequences(
            acc, feat, "test", PRE["scaler"], PRE["vocab"], MAX_LEN
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"invalid event sequence: {type(exc).__name__}: {str(exc)[:140]}",
        )
    with torch.no_grad():
        logits = _MODEL(
            torch.from_numpy(seq["x_num"]),
            torch.from_numpy(seq["x_cat"]),
            torch.from_numpy(seq["lengths"]),
        )
        prob = float(torch.sigmoid(logits)[0])
    th = PRE["thresholds"]
    return {
        "score": round(prob, 6),
        "n_events_scored": int(seq["lengths"][0]),
        "flagged_f1": bool(prob >= float(th["f1"])),
        "flagged_capacity10": bool(prob >= float(th["capacity"])),
        "thresholds": th,
        "model": "torch_gru_torchscript",
        "caveat": "thresholds selected on the 2026-10 validation month; synthetic model",
    }

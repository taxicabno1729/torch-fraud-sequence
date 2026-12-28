# torch-fraud-sequence

A PyTorch sequence model for account-level payment fraud (account takeover vs
card testing), benchmarked against tabular baselines with a strict account- and
time-disjoint split, causal (prior-only) event features, validation-only
threshold selection and committed `results.json`. Trained on CPU in seconds on
a fully synthetic, reproducible dataset.

> **Synthetic benchmark.** 2,000 synthetic accounts, hand-designed fraud
> patterns, 300-account test month. The numbers show the pipeline works and
> where the baselines fail; they are **not** evidence of real-world fraud
> performance.

## Live demo

- **Swagger UI:** https://torch-fraud-sequence.onrender.com/docs
- **Health:** https://torch-fraud-sequence.onrender.com/health

`POST /score` accepts an event sequence. Hosted on Render's free plan; the service sleeps when idle (first load 30–60 s) and there is no root page — use `/docs`.

## Task and protocol

- **Unit:** one account = a sequence of 15–48 payment events; label
  `compromised` (account takeover or card-testing).
- **Splits (account- AND time-disjoint):**

| Split | Month | Accounts | Events | Fraud | Fraud rate | ATO / card-testing |
|---|---|---|---|---|---|---|
| train | 2026-09 | 1,400 | 44,264 | 156 | 11.14% | 85 / 71 |
| val | 2026-10 | 300 | 9,384 | 36 | 12.00% | 22 / 14 |
| test | 2026-11 | 300 | 9,495 | 44 | 14.67% | 26 / 18 |

  No account appears in two splits; every train event precedes every val event,
  which precede test. Realized prevalence drifts up (11.1% → 12.0% → 14.7%),
  partly built in and partly sampling noise — PR-AUC is prevalence-sensitive,
  so the test PR-AUC is flattered; ROC-AUC is the fairer comparison.
- **Overlapping classes:** legitimate accounts also travel (3–6 foreign/higher
  events in a window, 16%) and retry declined online payments (2–4 small
  declines, 13%). Fraud tails are short (2–10 events) and 25% of ATO tails are
  "subtle" (smaller amount shift, less foreign/new-device) so the task is not
  separable by naive rules.
- **Leakage discipline (`src/features.py`):** all `prior_*` features,
  `amount_vs_prior`, `secs_since_prev_log` and `prior_events_24h` at event t use
  strictly earlier events only. Scaler and categorical vocabularies are fitted
  on the train split only; thresholds are selected on validation only (test is
  evaluated once). Account-level aggregates for the tabular baselines summarise
  the account's own sequence (valid for account scoring; the sequence model sees
  the same events through its causal per-event features).

## Models

| Model | Params | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| Logistic regression (15 account aggregates) | 16 | 0.7988 | 0.7127 | 0.8665 | 0.0723 | 0.0525 |
| HistGradientBoosting (200 iters, depth 3) | – | 0.7826 | 0.6916 | 0.8812 | 0.0760 | 0.0333 |
| **GRU** (emb 4, hidden 32, 1 layer) | 5,549 | **0.9730** | **0.9221** | **0.9614** | **0.0321** | **0.0328** |
| Transformer encoder (1 layer, d_model 32, 4 heads, ff 64) | 10,989 | 0.9228 | 0.8507 | 0.9206 | 0.0531 | 0.0353 |

Common setup: unweighted BCEWithLogits, Adam (lr 3e-3, weight decay 1e-4),
batch 64, ≤25 epochs, early stopping on validation PR-AUC (patience 5), CPU
single thread, seed 42. GRU stops at epoch 13/18 (best), transformer at 8/13.
Training time ≈ 2.6 s (GRU) / 3.5 s (transformer) on 44k train events. Two full
runs reproduced identical metrics.

### Operating points (thresholds selected on the October validation month)

| Model | Val-F1 threshold → test P / R / F1 | Recall at ≥95% precision (test P / R) | 10%-capacity cut → test alert rate (n) |
|---|---|---|---|
| Logistic regression | 0.714 / 0.568 / 0.633 | 0.386 (P 0.944) | 9.3% (28) |
| HistGradientBoosting | 0.733 / 0.500 / 0.595 | 0.432 (P **0.792**) | 11.0% (33) |
| **GRU** | **0.870 / 0.909 / 0.889** | **0.705 (P 0.969)** | 12.7% (38) |
| Transformer | 0.829 / 0.773 / 0.800 | 0.636 (P **0.875**) | 13.7% (41) |

### Per-fraud-type recall (at each model's val-F1 threshold, test month)

| Model | ATO recall | Card-testing recall | Clean-account false-positive rate |
|---|---|---|---|
| Logistic regression | 0.462 | 0.722 | 3.9% |
| HistGradientBoosting | 0.308 | 0.778 | 3.1% |
| **GRU** | **0.846** | **1.000** | 2.3% |
| Transformer | 0.692 | 0.889 | 2.7% |

## What the results actually show

1. **Sequence order matters most for account takeover.** The GRU beats the best
   tabular baseline by ~0.21 PR-AUC / ~0.08 ROC-AUC (0.922 vs 0.713 PR-AUC;
   0.961 vs 0.881 ROC-AUC). Tabular aggregates catch card-testing bursts
   (recall 0.72–0.78) but miss ATO (recall 0.31–0.46); the GRU gets 0.85 ATO and
   1.00 card-testing. The transformer lands between (0.851 PR-AUC, ATO 0.69).
2. **Precision floors drift out of time.** A threshold chosen on October for
   ≥95% precision holds for the GRU (test P 0.969), but logistic drops to 0.944,
   transformer 0.875 and HistGradientBoosting **0.792**. HGB was the best
   calibrated tabular model (ECE 0.033) yet its precision at a fixed cut moved
   most — calibration alone does not protect a threshold under drift; re-derive
   thresholds on recent data.
3. **Prevalence drift confounds PR-AUC.** Test fraud rate is 14.7% vs 11.1%
   train (partly by design, partly 300-account noise). Average precision rises
   mechanically with prevalence; read PR-AUC alongside ROC-AUC and the fixed
   alert-volume cuts. At the 10%-capacity cut the GRU's test alert rate is 12.7%
   (not 10%) for the same reason.
4. **The GRU's F1-optimal cut flags 15.3% of accounts** (46/300) for 0.870
   precision / 0.909 recall — above the nominal 10% capacity. Capacity
   thresholds, not F1 thresholds, are what fit a review queue; at the capacity
   cut the GRU gets 0.895 precision / 0.773 recall on 38 alerts, and total
   false positives on clean accounts are 4/256 (1.6%) vs 6/256 at F1.
5. **Inference is cheap on CPU:** 5.27 ms for the 300-account test month
   (17.6 µs/account) for the GRU, 20.9 ms (69.8 µs/account) for the transformer;
   this excludes HTTP/feature overhead and is not a serving benchmark.

## Leakage tests (red flags if they ever fail)

- Mutating the last 3 events of an account leaves every feature of earlier
  events bit-identical, and the first mutated row's `prior_*` columns unchanged
  (`tests/test_features.py`).
- The first event of every account has zero prior count/means/rates.
- `prior_events_24h` counts strictly earlier events (0,1,2,3 on hourly data).
- Scaler means equal train-split statistics; unseen categories map to reserved
  embedding 0.
- Mutating one account's events changes no other account's features.
- Train, val and test accounts are disjoint and time windows strictly ordered
  (asserted against the CSVs).

## Serving: TorchScript + FastAPI

`src/train_all.py` exports traced `artifacts/gru_torchscript.pt` (and the
transformer) plus `artifacts/preprocessor.json` (train-fitted scaler/vocab,
max length 48, validation thresholds).

```bash
uvicorn src.api:app --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/score -H 'content-type: application/json' \
  -d '{"home_country":"US","events":[{"timestamp":"2026-11-02T10:00:00","amount_usd":42.5,"channel":"online","category":"digital","country":"US","device_id":"D1-0","is_new_device":0,"is_declined":0}]}'
```

Returns `score`, `n_events_scored`, `flagged_f1`, `flagged_capacity10`,
thresholds and model name. Events are capped at 48 (the training max
sequence length); malformed timestamps, >48 events, negative amounts and empty
event lists return 422. A test verifies an API score matches a direct
TorchScript pipeline score within 2e-4. The API has **no authentication**, and
`is_new_device` / `is_declined` / device ids are supplied by the caller — do
not expose as-is.

## Limitations

- **Synthetic, hand-designed data** (seed 24): no claim of real-world fraud
  performance. Patterns are deliberately overlapping but still invented.
- **Small test month:** 300 accounts, 44 fraud (26 ATO, 18 card testing). One
  false positive shifts precision by ~2–3 points; no confidence intervals or
  repeated-seed variance estimates (single seed 42, deterministic).
- **Prevalence drift** 11.1% → 12.0% → 14.7% across months (design + sampling);
  PR-AUC comparisons inflate with prevalence, thresholds are unstable across
  months.
- **Account-level, offline scoring:** scores need the whole 1–48-event sequence;
  this is not real-time per-transaction decisioning. Tabular baseline aggregates
  use full-sequence stats (legit at account scoring time, not for event
  streaming).
- **Small models, no tuning:** hidden 32 / d_model 32, 1 layer, unweighted BCE,
  default Adam; no hyperparameter search, no class weighting, no ensembling.
  The transformer underperforms the GRU here; that may change with tuning/longer
  sequences.
- **TorchScript is traced** (not scripted): dynamic batch works in tests, but
  input length is capped at the trained max (48). Unknown channel/category
  strings silently map to the reserved unknown embedding.
- **No auth/rate limiting/PII controls**, inputs are caller-supplied; the API
  is a demonstration surface.

## Reproduce

```bash
pip install -r requirements.txt        # torch CPU wheel: pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python3 scripts/generate_data.py       # seed 24 -> data/accounts.csv, data/events.csv
python3 -m src.train_all               # trains 4 models, writes results.json + artifacts/
python3 -m pytest -q                   # 30 tests
python3 scripts/smoke_train.py         # 1-epoch CPU smoke train (~1 s, CI)
```

CI installs the CPU torch wheel, runs the 1-epoch smoke train and `pytest`.

## Tests (30 passed locally, 4.9 s)

- **features**: causal no-future mutation test, first-event zeros, 24h prior
  count, aggregate maths, padding, train-only scaler/vocab, unknown-category
  mapping, cross-account isolation.
- **metrics**: AUC/PR-AUC/Brier/log-loss, confusion, F1-optimal threshold,
  ≥95%-precision floor (incl. impossible floor), capacity quantile, ECE /
  reliability, null-threshold serialization.
- **torch_models**: forward shapes/ranges for GRU and transformer, padding
  invariance (garbage in padded positions), seeded training determinism (same
  predictions/history), TorchScript trace round-trip, same-seed init, smoke
  timing budget.
- **results**: dataset/split protocol (disjoint accounts, ordered time windows,
  counts, fraud types), metric identities at all operating points, model
  selection = max val PR-AUC, sequence models beat tabular baselines, GRU holds
  the 95% floor while HGB drifts, ATO failure of tabular baselines, parameter
  counts match architectures, training/TorchScript artifact checks.
- **api**: health, API score equals direct TorchScript pipeline (≤2e-4), fraud
  vs clean ordering in test month, 422 on empty/too-many events/missing fields/
  negative amount/bad timestamp.

## Files

- `scripts/generate_data.py` — deterministic synthetic dataset (seed 24)
- `scripts/smoke_train.py` — CI 1-epoch smoke train
- `src/features.py` — causal event features, account aggregates, tensors
- `src/torch_models.py` — GRU and transformer classifiers, training loop
- `src/metrics.py` — metrics, threshold selection, calibration
- `src/train_all.py` — baselines + sequence models → `results.json`, artifacts
- `src/api.py` — TorchScript FastAPI `/score`
- `data/accounts.csv`, `data/events.csv` — committed synthetic dataset
- `artifacts/` — TorchScript models, train-fitted preprocessor
- `tests/` — 30 tests

# Model Monitoring & Drift Detection Service

An end-to-end ML monitoring loop: a FastAPI service serves predictions from a
RandomForest model trained on the [UCI Default of Credit Card Clients
dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
logs every request to SQLite, detects data drift against the training
distribution with [Evidently AI](https://www.evidentlyai.com/), fires an
alert when drift crosses a threshold, and triggers a gated retrain that only
promotes a challenger model if it beats production.

## Why this exists

Models silently degrade in production as the input distribution shifts away
from what they were trained on. This project demonstrates the full
production-ML safety net for that problem: **predict → log → detect drift →
alert → retrain → evaluate before promoting** — not just training a model.

## Architecture

```
                ┌────────────────┐        ┌──────────────────┐
  client ──────▶│  FastAPI        │───────▶│  SQLite            │
  POST /predict │  /predict       │  log   │  predictions        │
                │  /health        │        │  drift_reports       │
                │  /reload_model  │        │  retrain_events        │
                └────────────────┘        └─────────┬────────────┘
                        ▲                            │
                        │ POST /reload_model          │ read last N rows
                        │                            ▼
                ┌────────────────┐        ┌──────────────────┐
                │  retrain.py     │◀───────│  check_drift.py    │
                │  challenger vs. │ flags  │  Evidently         │
                │  production,    │ retrain│  DataDriftPreset    │
                │  promote if     │_needed │  vs reference_data   │
                │  better         │        │  .csv                │
                └────────────────┘        └─────────┬────────────┘
                                                      │ drift_share >= 0.3
                                                      ▼
                                            ┌──────────────────┐
                                            │  Slack webhook /    │
                                            │  console alert       │
                                            └──────────────────┘

                        ┌──────────────────────┐
                        │  Streamlit dashboard    │
                        │  (app/dashboard.py)      │
                        │  reads SQLite directly    │
                        └──────────────────────┘
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements.txt

python train.py                # fetches dataset, trains model_v1, saves reference_data.csv
uvicorn main:app --reload      # starts the API on :8000
```

### Or with Docker

```bash
docker-compose up --build
```

Starts the API on `:8000` and the dashboard on `:8501`. The API container
trains `model_v1` automatically on first boot if no manifest exists yet.
`data/`, `models/`, and `reports/` are bind-mounted so artifacts persist
across container restarts and are visible on the host.

## Demo script

1. **Start the service**
   ```bash
   uvicorn main:app --reload
   ```
2. **Send normal traffic** (no drift expected)
   ```bash
   python simulate_drift.py --n 300
   python check_drift.py
   ```
3. **Simulate drift** — shifts 8 of the 23 features (credit limits up, customer
   base older, repayment status worse across the last 4 billing cycles, bills
   higher) to mimic a real economic-downturn-style distribution shift, then
   re-checks:
   ```bash
   python simulate_drift.py --n 400 --drift
   python check_drift.py
   ```
   This pushes the drift share above the `0.3` threshold, prints/sends an
   alert listing the top drifted features, saves an HTML report under
   `reports/`, and sets `retrain_needed=1` in the `drift_reports` table.
4. **Retrain and promote (if the challenger wins)**
   ```bash
   python retrain.py
   curl -X POST localhost:8000/reload_model   # picks up the new model if promoted
   ```
5. **View the dashboard**
   ```bash
   streamlit run app/dashboard.py
   ```
   Shows prediction volume over time, the latest drift score + top drifted
   features, and the full retrain history.

### Manual single prediction

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
  "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
  "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689, "BILL_AMT4": 0,
  "BILL_AMT5": 0, "BILL_AMT6": 0, "PAY_AMT1": 0, "PAY_AMT2": 689,
  "PAY_AMT3": 0, "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0
}'
```

## Alerting

Set `SLACK_WEBHOOK_URL` to get real Slack alerts; otherwise `check_drift.py`
prints the alert to the console (still demoable, screenshot-friendly).

```bash
export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."
```

## Results (from a real end-to-end run)

| Stage | Metric | Value |
|---|---|---|
| Baseline model (`model_v1`) | Test accuracy / ROC-AUC (6,000 held-out rows) | 0.817 / 0.773 |
| Drift check, normal traffic (300 requests) | Drift share (columns flagged) | 0.087 (2/23) — **no alert** |
| Drift check, shifted traffic (400 requests, 8/23 features shifted) | Drift share (columns flagged) | 0.348 (8/23) — **alert fired**, `retrain_needed=1` |
| Gated retrain (`model_v2`) | Test accuracy / ROC-AUC | 0.826 / 0.798 — **beat production, auto-promoted** |

The full loop was run for real, not just written: normal traffic produces a
clean drift report; injecting a distribution shift on 8 of 23 features
(credit limits up, customer base older, repayment status worse across the
last 4 billing cycles, bills higher) reliably pushes the drift share past the
`0.3` threshold and fires the alert; `retrain.py` then trains a challenger,
evaluates it against a held-out set, and only promotes it because it actually
beat the production model's AUC — the promotion is a real comparison, not a
rubber stamp.

### Dashboard

![Streamlit dashboard showing 700 predictions logged, 2 drift checks, 1 retrain event, a 0.35 latest drift share with AGE/PAY_0/PAY_2/PAY_3/PAY_4 as top drifted features, and a retrain history table showing v1 to v2 promoted at AUC 0.7731 to 0.7977](reports/figures/dashboard.png)

This is the Streamlit dashboard (`app/dashboard.py`) after running the demo
script end-to-end. The three top-line numbers (700 predictions, 2 drift
checks, 1 retrain event) are the full audit trail of that run. The bar chart
shows the top drifted features from the *second* drift check — the one run
against the artificially shifted traffic — which correctly surfaces `AGE`
and three of the four shifted `PAY_*` repayment-status columns. The retrain
history table at the bottom is the actual promotion decision: challenger
`v2` beat production `v1` on AUC (0.7731 → 0.7977) and got auto-promoted
(`promoted=1`) — a real, evaluated decision, not an assumption that retraining
helps. Note "Retrain needed?" reads **No** in this screenshot because
`retrain.py` clears the flag once it has acted on it, not because drift
wasn't detected — the drift share above it (0.35) and the retrain row below
it are the evidence that it was.

## Key challenges

Two real bugs surfaced while building this, both worth calling out because
they're the kind of thing that silently corrupts a monitoring signal in
production:

- **Evidently's `DatasetDriftMetric.result["drift_share"]` is not the
  computed drift share** — it's the *configured threshold* Evidently uses
  internally (default `0.5`) to decide `dataset_drift: true/false`. The
  actual fraction of drifted columns is `share_of_drifted_columns`. Reading
  the wrong key meant every drift check reported a flat `0.5` regardless of
  the real data, which would have fired (or silently missed) every alert.
  Caught by comparing `report.as_dict()` output against expectations on data
  I knew wasn't drifted.
- **`ucimlrepo` serves this dataset with generic `X1..X23` column names**,
  not the documented feature names (`LIMIT_BAL`, `AGE`, `PAY_0`, …). Since
  `simulate_drift.py`'s `DRIFT_SHIFTS` dict keyed on the real names, the
  `--drift` flag was silently a no-op — the columns it tried to shift didn't
  exist in the dataframe. Fixed by renaming columns to the UCI-documented
  names right after fetch, using the mapping in the dataset's own variable
  metadata (`dataset.variables`).

## Project layout

```
train.py            # trains model_v1, saves reference_data.csv + manifest.json
main.py              # FastAPI app: /predict, /health, /reload_model
db.py                # SQLite schema + helpers (predictions, drift_reports, retrain_events)
check_drift.py       # Evidently DataDriftPreset vs reference_data.csv, alert + flag
simulate_drift.py    # generates normal or drifted synthetic traffic
retrain.py           # retrains challenger, promotes only if it beats production
app/dashboard.py     # Streamlit dashboard reading directly from SQLite
Dockerfile           # image used by both the API and dashboard services
docker-compose.yml   # api (:8000) + dashboard (:8501), one-command run
data/                # cached dataset, reference_data.csv, monitoring.db
models/              # model_v{n}.pkl + manifest.json (version history)
reports/             # Evidently HTML drift reports
```

## Limitations

- Drift is checked on-demand (`python check_drift.py`), not on a scheduler —
  fine for a demo, add APScheduler/cron for a long-running deployment.
- Retraining reuses the original dataset with a different split to stand in
  for "newly available labeled data" — a real system would need a labeling
  / delayed-feedback pipeline to get ground truth for production traffic.
- SQLite is used for speed of setup; swap for Postgres for concurrent
  writers for a real deployment.

## Dataset

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
— 30,000 rows, 23 features (credit limit, demographics, payment history,
bill amounts), binary target: default on next month's payment.

# Model Monitoring & Drift Detection Service — 1-Day Build Guide

**Goal:** Ship a working, demoable service that wraps a model, logs predictions, detects data drift with Evidently AI, and triggers an alert + retrain. Optimized for a single day (or a few focused hours) using Claude Code to generate each phase.

**Time budget:** ~6–8 hours total. Cut anything marked *(optional)* if you're short on time — the core loop (predict → log → drift report → alert) is what matters for the CV story.

---

## 0. Before you start (10 min)

Pick a boring, well-known dataset + model so you don't waste time on ML itself:
- **Recommended:** UCI/Kaggle "Credit Card Default" or "California Housing" or a churn dataset. Anything tabular with numeric + categorical features works well with Evidently.
- Train a simple sklearn model (RandomForest or XGBoost) — accuracy doesn't matter, this isn't the point of the project.

Create the repo and open it in Claude Code:
```bash
mkdir model-monitoring-service && cd model-monitoring-service
git init
```

---

## Phase 1 — Core prediction service (60–90 min)

**Prompt for Claude Code:**
> Set up a FastAPI project with a `/predict` endpoint that wraps a scikit-learn model trained on [dataset]. Every prediction should be logged to a Postgres (or SQLite for speed) table with timestamp, input features, prediction, and model version. Include a `train.py` script that trains and saves the model, and a Dockerfile.

**Checklist:**
- [ ] `train.py` trains a model on your dataset, saves as `model_v1.pkl`
- [ ] `main.py` FastAPI app with `/predict` and `/health`
- [ ] Logging middleware/dependency writes every request+response to DB
- [ ] `docker-compose.yml` with API + DB
- [ ] Test it: `curl -X POST localhost:8000/predict -d '{...}'`

⏱️ **Time-save tip:** use SQLite instead of Postgres if you want to skip DB container setup entirely — swap later if you want the extra infra credit.

---

## Phase 2 — Drift detection with Evidently (60–90 min)

**Prompt for Claude Code:**
> Add a script `check_drift.py` that pulls the last N logged predictions from the DB as the "current" dataset, compares them against a stored `reference_data.csv` (a sample of the training data) using Evidently's `Report` with `DataDriftPreset`, and saves the HTML report plus a JSON summary with a drift score. Also add an APScheduler job that runs this every 5 minutes in dev (or every hour in prod).

**Checklist:**
- [ ] `reference_data.csv` saved at training time (sample of training distribution)
- [ ] `check_drift.py` runs Evidently's `DataDriftPreset` (current API — not the old `Dashboard`/`Tab` interface)
- [ ] Report saved as HTML (for demo) + drift score written to DB
- [ ] Scheduler wired up (APScheduler is fastest to set up)

**Note on Evidently API:** the library changed its interface — use `Report(metrics=[DataDriftPreset()])` style, not the deprecated `Dashboard` class. If Claude Code generates old-style code, tell it to check the current Evidently docs/API.

⏱️ **Time-save tip:** skip the scheduler entirely and just make `check_drift.py` runnable on demand (`python check_drift.py`) — you can call it manually in your demo. Add the scheduler only if time allows.

---

## Phase 3 — Simulate drift + alerting (45–60 min)

This is the part that makes your demo *actually show something*, so don't skip it.

**Prompt for Claude Code:**
> Write a script `simulate_drift.py` that generates synthetic "production" data by shifting the distribution of 1–2 features (e.g., add a constant offset or change the mean/variance) and sends it through `/predict` in a loop to populate the logs. Then add alerting: when the drift score from `check_drift.py` exceeds a threshold (e.g. 0.3), send a Slack webhook message listing the top drifted features, and write a `retrain_needed=True` flag to the DB.

**Checklist:**
- [ ] `simulate_drift.py` pushes shifted data through the API
- [ ] Drift check picks it up and flags drift
- [ ] Slack webhook fires with a clear message (use a free Slack workspace + incoming webhook — takes 5 min to set up)
- [ ] `retrain_needed` flag stored

⏱️ **Time-save tip:** if you don't want to set up Slack, just print/log the alert clearly and screenshot it — still tells the story. Slack is a nice-to-have, not essential.

---

## Phase 4 — Retraining trigger (30–45 min) *(optional but strong)*

**Prompt for Claude Code:**
> Write `retrain.py` that checks the `retrain_needed` flag, retrains the model on the latest logged data, evaluates it against a holdout set, and only replaces the production model if the new one performs better. Version models as `model_v{n}.pkl` with a `manifest.json` tracking version, training date, and eval metrics.

**Checklist:**
- [ ] Retrain only triggers on the flag
- [ ] New model evaluated before promotion (this is the detail that shows production-ML judgment)
- [ ] Manifest file tracks model history

⏱️ **If short on time:** a stub that just retrains and logs "would promote: yes/no" is enough — you don't need real evaluation rigor for a portfolio piece.

---

## Phase 5 — Dashboard (45–60 min) *(optional, high visual payoff)*

**Prompt for Claude Code:**
> Build a Streamlit dashboard with: prediction volume over time (line chart), latest drift score + top drifted features (bar chart), and retrain history (table). Read directly from the DB.

⏱️ **Time-save tip:** Streamlit is the fastest way to get something screenshot-worthy — prioritize this over Phase 4 if you're choosing between them.

---

## Phase 6 — Polish for the CV (30 min) — do NOT skip

**Prompt for Claude Code:**
> Write a README with: a one-paragraph project summary, an architecture diagram (ASCII or Mermaid), setup instructions (`docker-compose up`), and a "demo script" section showing exactly which commands to run to trigger drift and see the alert fire live.

**Checklist:**
- [ ] README has architecture diagram
- [ ] One-command run: `docker-compose up`
- [ ] Clear demo script: e.g. "1) start service, 2) run `simulate_drift.py`, 3) run `check_drift.py`, 4) see Slack alert / dashboard update"
- [ ] 2–3 screenshots or a short GIF of the drift report + alert in the README
- [ ] Push to GitHub with a clean commit history (a few meaningful commits, not one giant blob)

---

## If you only have 3–4 hours (minimum viable version)

Cut to just:
1. Phase 1 (predict + log) — SQLite, skip Postgres
2. Phase 2 (drift check) — run manually, skip scheduler
3. Phase 3 (simulate drift + print/log alert) — skip Slack if needed
4. Phase 6 (README + demo script) — this is what a recruiter actually reads

That's still a legitimate, demoable "predict → log → detect drift → alert" loop, which is the whole story.

---

## CV bullet (use once it's built)

> Built an end-to-end ML monitoring service (FastAPI + Evidently AI) that logs predictions, detects data/concept drift in real time, and auto-triggers retraining — reducing manual model-health checks and demonstrating production ML risk management.

Lead with the problem it solves, not the tool list — that's what makes it read as judgment rather than a tutorial follow-along.
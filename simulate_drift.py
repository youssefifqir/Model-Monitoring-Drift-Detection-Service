"""Generate synthetic "production" traffic with a distribution shift and
send it through /predict to populate the logs, so check_drift.py has
something interesting to detect.

Usage:
    python simulate_drift.py --n 500 --drift          # shifted traffic
    python simulate_drift.py --n 500                  # normal traffic (no drift)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API_URL = "http://localhost:8000/predict"

# Features to perturb to simulate a real-world distribution shift: an economic
# downturn where credit limits rise, the customer base skews older, repayment
# status worsens across the last few billing cycles, and bills run higher.
# 8 of 23 columns shift (~35% of features) — enough to clear ALERT_THRESHOLD
# without shifting the whole schema, which is what an on-demand check can
# realistically pick up as "the input distribution has changed."
DRIFT_SHIFTS = {
    "LIMIT_BAL": lambda s: s * 1.8 + 50000,    # credit limits shift up
    "AGE": lambda s: s + 15,                    # customer base skews older
    "PAY_0": lambda s: s + 2,                   # payment delays worsen (most recent month)
    "PAY_2": lambda s: s + 2,
    "PAY_3": lambda s: s + 2,
    "PAY_4": lambda s: s + 2,
    "BILL_AMT1": lambda s: s * 1.5,             # outstanding bills grow
    "BILL_AMT2": lambda s: s * 1.5,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="number of requests to send")
    parser.add_argument("--drift", action="store_true", help="apply distribution shift")
    parser.add_argument("--url", default=API_URL)
    args = parser.parse_args()

    reference = pd.read_csv(Path("data") / "reference_data.csv")
    sample = reference.sample(n=args.n, replace=True, random_state=None).reset_index(drop=True)

    if args.drift:
        for col, shift_fn in DRIFT_SHIFTS.items():
            if col in sample.columns:
                sample[col] = shift_fn(sample[col])
        print(f"Applying drift shift to columns: {list(DRIFT_SHIFTS.keys())}")
    else:
        print("Sending traffic with no distribution shift.")

    ok, failed = 0, 0
    for _, row in sample.iterrows():
        payload = row.to_dict()
        try:
            resp = requests.post(args.url, json=payload, timeout=5)
            if resp.status_code == 200:
                ok += 1
            else:
                failed += 1
                print(f"Request failed ({resp.status_code}): {resp.text[:200]}")
        except requests.RequestException as e:
            failed += 1
            print(f"Request error: {e}")

    print(f"Done. {ok} succeeded, {failed} failed, out of {len(sample)}.")


if __name__ == "__main__":
    main()

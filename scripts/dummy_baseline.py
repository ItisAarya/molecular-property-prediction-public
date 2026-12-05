"""
scripts/dummy_baseline.py

What does a model that has learned nothing score on these splits?

    python -m scripts.dummy_baseline

Writes `results/metrics/dummy_baseline.csv`, one row per (dataset, split variant).

WHY THIS EXISTS
---------------
Section 5.7 reports a motif-only arm whose RMSE on ESOL is 2.383 logS and on FreeSolv 3.438
kcal/mol. Those sound like weak predictions. They are not predictions at all: the training-mean
constant scores better on both. A number is only "weak signal" relative to the floor, and the
floor was never in the table, so the reader could not tell the difference between a model that
learned a little and a model that learned nothing.

The floor is the same constant predictor the metric code already implies:

    regression      predict the training-split mean of each task, score test RMSE in chemical
                    units (`reg_metrics` applies the same de-standardisation as every other
                    regression number in the paper)
    classification  predict a constant, which ranks every test molecule equally and gives
                    AUC 0.5 by definition; reported as 0.5 rather than measured, because a
                    tie-broken empirical estimate would wander around 0.5 by a few thousandths
                    and invite the reader to over-read the wobble

This is deliberately *not* folded into `scripts/probe_motifs.py`. That script regenerates the
three arms the paper's archived motif numbers come from, and re-running it to add a column
would put 1,254 archived fits at risk of drifting under a library that has moved since. This
reads the same pools and the same split indices and writes a separate archive.
"""

import json
import os

import numpy as np
import pandas as pd

from src.data.materialize import dataset_names
from src.eval.metrics import is_classification, reg_metrics

POOL_DIR = os.path.join("data", "pool")
SPLIT_DIR = os.path.join("data", "splits")
MET = os.path.join("results", "metrics")
OUT = os.path.join(MET, "dummy_baseline.csv")
VARIANTS = ["deepchem"] + [f"seed{i}" for i in range(5)]


def scorable_tasks(y, train, test):
    """Tasks with at least one measured label on both sides. Mirrors the probe's own filter."""
    keep = []
    for t in range(y.shape[1]):
        if np.isfinite(y[train, t]).any() and np.isfinite(y[test, t]).any():
            keep.append(t)
    return keep


def run_split(ds, variant):
    cls = is_classification(ds)
    z = np.load(os.path.join(POOL_DIR, f"{ds}_ecfp.npz"), allow_pickle=True)
    y = np.asarray(z["y"], dtype=np.float64)

    path = os.path.join(SPLIT_DIR, f"{ds}_{variant}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        splits = json.load(f)
    train = np.asarray(splits["train"], dtype=int)
    test = np.asarray(splits["test"], dtype=int)

    tasks = scorable_tasks(y, train, test)
    if not tasks:
        return None

    if cls:
        # A constant score ranks every molecule equally: AUC is 0.5 by definition.
        return {"dataset": ds, "variant": variant, "metric": "auc", "value": 0.5,
                "n_tasks": len(tasks)}

    # Predict the training mean of each task, ignoring unmeasured labels.
    preds = np.column_stack([
        np.full(len(test), np.nanmean(y[train, t])) for t in tasks
    ])
    truth = y[np.ix_(test, tasks)]
    m = reg_metrics(truth, preds, dataset=ds)
    return {"dataset": ds, "variant": variant, "metric": "rmse", "value": float(m["rmse"]),
            "n_tasks": len(tasks)}


def main():
    rows = []
    for ds in dataset_names():
        for variant in VARIANTS:
            r = run_split(ds, variant)
            if r:
                rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(MET, exist_ok=True)
    df.to_csv(OUT, index=False)

    seeded = df[df.variant != "deepchem"]
    summary = seeded.groupby(["dataset", "metric"]).value.mean().reset_index()
    print("Constant-predictor floor, mean over the five seeded splits:\n")
    print(summary.to_string(index=False))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()

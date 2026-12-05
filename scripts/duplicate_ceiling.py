"""
scripts/duplicate_ceiling.py

What is the best test AUC any model could score on ClinTox, given the contradictory duplicates?

    python -m scripts.duplicate_ceiling

Writes `results/metrics/duplicate_ceiling.csv`, one row per (dataset, task, split variant).

WHY THIS EXISTS
---------------
Section 4.1 canonicalises the SMILES of ClinTox and BBBP so that a sequence model can no longer
read the source list off the notation. Canonicalisation does not deduplicate, and `src/data/
smiles.py` does not claim to: after it, the 19 ClinTox molecules that entered the dataset twice
-- once as approved, once as failed -- are two identical feature vectors carrying opposite
labels. Section 4.2 reports that those groups exist. It does not report what they cost.

They cost a bounded amount, and the bound is computable without training anything. Two molecules
with identical features receive identical scores from any deterministic model, so each
contradictory pair contributes one positive-negative comparison that is forced to a tie. AUC
counts a tie as half a concordant pair, so k such pairs inside one test split cap AUC at

    1 - 0.5 * k / (P * N)

with P positives and N negatives among the measured test labels for that task. The ceiling is a
property of the data, not of the model, and it applies to every model in Table 5 equally.

This matters for reading Section 4.1: the canonicalised ClinTox scores sit near 0.85 AUC, far
enough below the ceiling that the duplicates are not what limits them. Reporting the ceiling is
what lets a reader draw that conclusion instead of guessing at it.
"""

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from src.data.materialize import dataset_names
from src.eval.metrics import is_classification

RDLogger.DisableLog("rdApp.*")

POOL_DIR = os.path.join("data", "pool")
SPLIT_DIR = os.path.join("data", "splits")
MET = os.path.join("results", "metrics")
OUT = os.path.join(MET, "duplicate_ceiling.csv")
VARIANTS = ["deepchem"] + [f"seed{i}" for i in range(5)]


def canonical(smiles):
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m) if m is not None else None


def conflicting_pairs(y, keys, idx, task):
    """Positive-negative comparisons forced to a tie among rows `idx`, for one task."""
    by_key = defaultdict(list)
    for i in idx:
        lab = y[i, task]
        if np.isfinite(lab):
            by_key[keys[i]].append(lab)
    pairs = 0
    for labs in by_key.values():
        pos = sum(1 for v in labs if v == 1)
        neg = sum(1 for v in labs if v == 0)
        pairs += pos * neg
    return pairs


def main():
    rows = []
    for ds in dataset_names():
        if not is_classification(ds):
            continue
        z = np.load(os.path.join(POOL_DIR, f"{ds}_ecfp.npz"), allow_pickle=True)
        y = np.asarray(z["y"], dtype=np.float64)
        keys = [canonical(str(s)) for s in z["smiles"]]

        for variant in VARIANTS:
            path = os.path.join(SPLIT_DIR, f"{ds}_{variant}.json")
            if not os.path.exists(path):
                continue
            test = np.asarray(json.load(open(path))["test"], dtype=int)
            for task in range(y.shape[1]):
                lab = y[test, task]
                lab = lab[np.isfinite(lab)]
                P, N = int((lab == 1).sum()), int((lab == 0).sum())
                if P == 0 or N == 0:
                    continue
                k = conflicting_pairs(y, keys, test, task)
                if k == 0:
                    continue
                rows.append({"dataset": ds, "task": task, "variant": variant,
                             "tied_pairs": k, "positives": P, "negatives": N,
                             "auc_ceiling": 1.0 - 0.5 * k / (P * N)})

    df = pd.DataFrame(rows)
    os.makedirs(MET, exist_ok=True)
    df.to_csv(OUT, index=False)

    if df.empty:
        print("No contradictory duplicate lands in any test split.")
    else:
        print("Test-split AUC ceilings imposed by contradictory duplicates:\n")
        g = df.groupby(["dataset", "task"]).agg(
            splits_affected=("variant", "count"),
            min_ceiling=("auc_ceiling", "min"),
            mean_ceiling=("auc_ceiling", "mean"))
        print(g.to_string())
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()

"""Step 5: paired bootstrap comparison of two models on the same participants.

    python 05_compare_models.py --work work --task AD_vs_CN --a rf --b logreg
Reads the participant-level predictions written by step 2 (or step 3 for eegnet) and reports the
difference in balanced accuracy and AUROC (a minus b) with a 95 % bootstrap interval over participants.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import common


def load(res, scheme, channels, task, model):
    df = pd.read_csv(res / f"predictions_{scheme}_{channels}ch_{task}_{model}.csv", index_col=0)
    classes = [c for c in C.TASKS[task]]
    return df["true"].values, df[classes], classes, df.index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--task", default="AD_vs_CN")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--scheme", default="grouped")
    ap.add_argument("--channels", default="all")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    a = ap.parse_args()
    res = Path(a.work) / "results"
    ya, Pa, classes, ia = load(res, a.scheme, a.channels, a.task, a.a)
    yb, Pb, _, ib = load(res, a.scheme, a.channels, a.task, a.b)
    assert list(ia) == list(ib), "the two models must be evaluated on the same participants"
    rng = np.random.default_rng(a.seed)
    n = len(ya)
    diffs = {"bacc": [], "auroc": []}
    for _ in range(a.n_boot):
        idx = rng.integers(0, n, n)
        if len(set(ya[idx])) < len(classes):
            continue
        ra = common.subject_metrics(ya[idx], Pa.iloc[idx].reset_index(drop=True), classes)
        rb = common.subject_metrics(ya[idx], Pb.iloc[idx].reset_index(drop=True), classes)
        for m in diffs:
            diffs[m].append(ra[m] - rb[m])
    full_a, full_b = common.subject_metrics(ya, Pa, classes), common.subject_metrics(ya, Pb, classes)
    for m, v in diffs.items():
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        print(f"{m}: {a.a}={full_a[m]:.3f}  {a.b}={full_b[m]:.3f}  difference={full_a[m] - full_b[m]:+.3f}  "
              f"95% CI [{lo:+.3f}, {hi:+.3f}]  ({'interval excludes 0' if lo > 0 or hi < 0 else 'interval includes 0'})")


if __name__ == "__main__":
    main()

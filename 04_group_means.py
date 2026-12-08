"""Step 4 (experiment E4): group-mean relative band power per electrode, and group differences.

    python 04_group_means.py --work work
Outputs (in <work>/results): group_means_relpower.csv and group_means_relpower.png
(heat maps of mean relative power per band and electrode for AD, FTD and CN, plus AD-CN and FTD-CN differences).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    a = ap.parse_args()
    feats, _ = common.load_data(a.work)
    out = Path(a.work) / "results"
    out.mkdir(parents=True, exist_ok=True)

    cols = {b: [f"relpow_{b}__{ch}" for ch in C.CHANNELS] for b in C.BANDS}
    # average windows within participants first, so that every participant counts equally
    per_subject = feats.groupby(["group", "subject"])[sum(cols.values(), [])].mean().reset_index()
    means = per_subject.groupby("group")[sum(cols.values(), [])].mean()
    rows = []
    for g in means.index:
        for b, cc in cols.items():
            for ch, c in zip(C.CHANNELS, cc):
                rows.append({"group": g, "band": b, "channel": ch, "mean_relative_power": means.loc[g, c]})
    pd.DataFrame(rows).to_csv(out / "group_means_relpower.csv", index=False)

    panels = [(g, means.loc[g]) for g in ["CN", "AD", "FTD"] if g in means.index]
    diffs = [(f"{g} - CN", means.loc[g] - means.loc["CN"]) for g in ["AD", "FTD"]
             if g in means.index and "CN" in means.index]
    fig, axes = plt.subplots(len(panels) + len(diffs), 1, figsize=(10, 2.2 * (len(panels) + len(diffs))))
    for ax, (title, ser) in zip(np.atleast_1d(axes), panels + diffs):
        M = np.array([[ser[c] for c in cols[b]] for b in C.BANDS])
        lim = np.abs(M).max() if "-" in title else None
        im = ax.imshow(M, aspect="auto", cmap="coolwarm" if "-" in title else "viridis",
                       vmin=-lim if lim else None, vmax=lim)
        ax.set_yticks(range(len(C.BANDS)), list(C.BANDS))
        ax.set_xticks(range(len(C.CHANNELS)), C.CHANNELS, fontsize=7)
        ax.set_title(title, fontsize=9, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(out / "group_means_relpower.png", dpi=200)
    print("saved", out / "group_means_relpower.csv", "and", out / "group_means_relpower.png")


if __name__ == "__main__":
    main()

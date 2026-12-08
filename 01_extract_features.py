"""Step 1: load the preprocessed recordings of ds004504, cut 4-s windows and extract features.

Usage
    python 01_extract_features.py --data data/ds004504 --out work
    python 01_extract_features.py --synthetic --out work_synth        # quick test without the real data
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import eeg_io
from features import extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="root folder of ds004504 (contains participants.tsv and derivatives/)")
    ap.add_argument("--out", default="work")
    ap.add_argument("--raw", action="store_true", help="use the raw recordings (cleaned here with clean_raw) instead of derivatives/")
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic recordings (pipeline test only)")
    ap.add_argument("--synthetic-per-group", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        subjects, signals = eeg_io.synthetic_dataset(n_per_group=args.synthetic_per_group)
    else:
        if not args.data:
            ap.error("--data is required unless --synthetic is used")
        subjects, signals = eeg_io.load_participants(args.data), None

    all_feats, kept = [], []
    t0 = time.time()
    for row in subjects.itertuples():
        if signals is not None:
            x = signals[row.subject]
        else:
            x, _ = eeg_io.load_signal(eeg_io.find_set_file(args.data, row.subject, use_derivatives=not args.raw),
                                      clean=args.raw)
        np.save(out / "cache" / f"{row.subject}.npy", x.astype(np.float32))
        df = extract_features(x)
        if df.empty:
            print(f"skipping {row.subject}: recording shorter than one window")
            continue
        df.insert(0, "subject", row.subject)
        df.insert(1, "group", row.group)
        all_feats.append(df)
        kept.append(row.subject)
        print(f"{row.subject} ({row.group}): {len(df)} windows   [{time.time() - t0:.0f}s]")

    feats = pd.concat(all_feats, ignore_index=True)
    subjects = subjects[subjects.subject.isin(kept)].copy()
    subjects["sex_num"] = (subjects["sex"] == "M").astype(int)
    subjects["n_windows"] = subjects.subject.map(feats.groupby("subject").size())
    feats.to_csv(out / "features.csv", index=False)
    subjects.to_csv(out / "subjects.csv", index=False)

    print("\nParticipants after quality control:")
    print(subjects.groupby("group").agg(n=("subject", "size"), age_mean=("age", "mean"), age_sd=("age", "std"),
                                        mmse_mean=("mmse", "mean"), windows=("n_windows", "sum")).round(2))
    print(f"\nSaved {len(feats)} windows x {feats.shape[1] - 3} features to {out / 'features.csv'}")


if __name__ == "__main__":
    main()

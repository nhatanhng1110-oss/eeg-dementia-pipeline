"""Step 3: EEGNet (Lawhern et al., 2018) on 4-second windows with patient-wise cross-validation.

Run step 1 first (it caches the resampled recordings in <work>/cache). Example
    python 03_eegnet.py --work work --tasks AD_vs_CN --repeats 3 --epochs 30

Within each training set, 15 % of the training participants are held out to choose the best epoch
(early stopping); test participants are never used for training or model selection.
Note: this script needs PyTorch and was not run in the environment where the package was prepared.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

import common
import config as C
import eeg_io


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_samples, n_classes, F1=8, D=2, F2=16, kernel=64, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel), padding="same", bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            nn.Flatten(), nn.Linear(F2 * (n_samples // 32), n_classes))

    def forward(self, x):
        return self.net(x)


def load_windows(work, subjects, cap, rng):
    """Cut windows from the cached recordings; z-score every channel inside each window."""
    X, subj, starts = [], [], []
    for s in subjects:
        w = eeg_io.cut_windows(np.load(Path(work) / "cache" / f"{s}.npy"))
        idx = np.arange(len(w))
        if cap and len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        w = w[idx]
        w = (w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-6)
        X.append(w.astype(np.float32))
        subj += [s] * len(idx)
    return np.concatenate(X)[:, None], np.array(subj)


def train_predict(Xtr, ytr, Xva, yva, Xte, n_classes, a, device):
    model = EEGNet(Xtr.shape[2], Xtr.shape[3], n_classes).to(device)
    weights = torch.tensor(len(ytr) / (n_classes * np.bincount(ytr, minlength=n_classes)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    best, best_state = np.inf, None
    for _ in range(a.epochs):
        model.train()
        perm = torch.randperm(len(ytr_t))
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b].to(device)), ytr_t[b].to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(torch.tensor(Xva).to(device)), torch.tensor(yva).to(device)).item()
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            out.append(torch.softmax(model(torch.tensor(Xte[i:i + 512]).to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--tasks", nargs="+", default=["AD_vs_CN"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-windows", type=int, default=150)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(a.work) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    feats, _ = common.load_data(a.work)
    meta = feats[["subject", "group"]].drop_duplicates("subject").reset_index(drop=True)
    rows, t0 = [], time.time()

    for task in a.tasks:
        classes = list(C.TASKS[task])
        m = meta[meta.group.isin(classes)].reset_index(drop=True)
        y_sub = m.group.map({c: i for i, c in enumerate(classes)}).values
        subs = m.subject.values
        rep_proba = []
        for r in range(a.repeats):
            rng = np.random.default_rng(a.seed + r)
            torch.manual_seed(a.seed + r)
            P = pd.DataFrame(0.0, index=subs, columns=classes)
            outer = StratifiedGroupKFold(n_splits=a.outer, shuffle=True, random_state=a.seed + r)
            for tr, te in outer.split(subs, y_sub, groups=subs):
                inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=a.seed + r)
                itr, iva = next(inner.split(tr, groups=subs[tr]))
                Xtr, str_ = load_windows(a.work, subs[tr][itr], a.train_windows, rng)
                Xva, sva = load_windows(a.work, subs[tr][iva], a.train_windows, rng)
                Xte, ste = load_windows(a.work, subs[te], None, rng)
                lab = dict(zip(subs, y_sub))
                ytr = np.array([lab[s] for s in str_])
                yva = np.array([lab[s] for s in sva])
                proba = train_predict(Xtr, ytr, Xva, yva, Xte, len(classes), a, device)
                agg = common.aggregate_to_subjects(ste, proba, classes)
                P.loc[agg.index] = agg.values
            rep_proba.append(P)
            print(f"[{time.time() - t0:6.0f}s] {task} repeat {r + 1}/{a.repeats} done")

        y_true = m.set_index("subject").group.loc[rep_proba[0].index].values
        per_rep = pd.DataFrame([common.subject_metrics(y_true, p, classes) for p in rep_proba])
        avg = sum(rep_proba) / len(rep_proba)
        ci = common.bootstrap_ci(y_true, avg, classes, n_boot=a.bootstrap, seed=a.seed)
        row = {"task": task, "model": "eegnet", "scheme": "grouped", "n_subjects": len(avg), "n_repeats": a.repeats}
        for k in per_rep.columns:
            row[f"{k}_mean"], row[f"{k}_sd"] = per_rep[k].mean(), per_rep[k].std(ddof=0)
        for k, (lo, hi) in ci.items():
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
        rows.append(row)
        pred = avg.copy()
        pred.insert(0, "true", y_true)
        pred["pred"] = np.asarray(classes)[avg.values.argmax(1)]
        pred.to_csv(out_dir / f"predictions_grouped_allch_{task}_eegnet.csv")
        print(per_rep.mean().round(3).to_dict())
    pd.DataFrame(rows).to_csv(out_dir / "summary_eegnet.csv", index=False)


if __name__ == "__main__":
    main()

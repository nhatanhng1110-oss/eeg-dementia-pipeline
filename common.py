"""Evaluation helpers shared by the classical and the deep-learning experiments."""
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)

import config as C

META_COLS = ["subject", "group", "win_start"]


def load_data(workdir):
    feats = pd.read_csv(f"{workdir}/features.csv")
    subjects = pd.read_csv(f"{workdir}/subjects.csv")
    return feats, subjects


def select_task(df, task):
    classes = C.TASKS[task]
    return df[df["group"].isin(classes)].reset_index(drop=True), list(classes)


def feature_columns(df, channels="all"):
    """Feature columns for the full montage, or per-channel features of a reduced montage.

    Connectivity features are region averages that need the full montage, so they are dropped
    when a reduced channel set is used.
    """
    cols = [c for c in df.columns if c not in META_COLS]
    if channels == "all":
        return cols
    keep = {"8": C.CHANNELS_8, "4": C.CHANNELS_4}[channels]
    return [c for c in cols if "__" in c and c.split("__")[1] in keep]


def aggregate_to_subjects(subjects_idx, proba, classes):
    """Mean class probability over each participant's windows."""
    d = pd.DataFrame(proba, columns=classes)
    d["subject"] = np.asarray(subjects_idx)
    return d.groupby("subject").mean()


def subject_metrics(y_true, proba, classes):
    """y_true: array of class names per participant; proba: DataFrame [participant x classes]."""
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[np.argmax(proba.values, axis=1)]
    res = {"bacc": balanced_accuracy_score(y_true, pred),
           "mcc": matthews_corrcoef(y_true, pred)}
    if len(classes) == 2:
        pos, neg = classes
        tn_fp = confusion_matrix(y_true, pred, labels=[neg, pos])
        tn, fp, fn, tp = tn_fp.ravel()
        res.update(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1),
                   f1=f1_score(y_true, pred, pos_label=pos))
        res["auroc"] = roc_auc_score((y_true == pos).astype(int), proba[pos].values) if len(set(y_true)) == 2 else np.nan
    else:
        res["macro_f1"] = f1_score(y_true, pred, average="macro")
        for c in classes:
            res[f"recall_{c}"] = (pred[y_true == c] == c).mean() if (y_true == c).any() else np.nan
        labs = sorted(classes)          # roc_auc_score needs the labels in sorted order
        try:
            res["auroc"] = roc_auc_score(y_true, proba[labs].values, multi_class="ovr",
                                         average="macro", labels=labs)
        except ValueError:
            res["auroc"] = np.nan
    return res


def bootstrap_ci(y_true, proba, classes, n_boot=2000, seed=C.RANDOM_SEED, metrics=("bacc", "auroc")):
    """95 % percentile interval from resampling participants with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    vals = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y_true[idx])) < len(classes):
            continue
        r = subject_metrics(y_true[idx], proba.iloc[idx].reset_index(drop=True), classes)
        for m in metrics:
            vals[m].append(r.get(m, np.nan))
    return {m: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for m, v in vals.items() if v}

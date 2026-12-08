"""Step 2: classical models with patient-independent validation (experiments E1, E2 and E3).

Examples
    # E1: patient-wise repeated 5-fold, all tasks, all models
    python 02_run_experiments.py --work work --scheme grouped

    # E2: same models with a leaky window-level split, then compare with the patient-wise result
    python 02_run_experiments.py --work work --scheme both

    # E3: reduced channel sets (connectivity features are dropped because they need all channels)
    python 02_run_experiments.py --work work --scheme grouped --channels 8
    python 02_run_experiments.py --work work --scheme grouped --channels 4

    # leave-one-subject-out for one model on one task
    python 02_run_experiments.py --work work --scheme loso --tasks AD_vs_CN --models rf

    # fast check that everything runs
    python 02_run_experiments.py --work work --scheme both --repeats 2 --models logreg rf
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, LeaveOneGroupOut,
                                     StratifiedGroupKFold, StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

import config as C
import common

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # xgboost is optional
    HAS_XGB = False

ALL_MODELS = ["majority", "confound", "logreg", "svm_linear", "svm_rbf", "rf", "xgb"]


def make_model(name, n_feat, seed, jobs):
    """Return (estimator, hyper-parameter grid). Scaling and feature selection live inside the pipeline,
    so they are fitted on training participants only."""
    k = min(60, n_feat)
    pre = [("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=k))]
    if name == "majority":
        return DummyClassifier(strategy="prior"), {}
    if name == "confound":      # age and sex only: how much of the label is predictable without EEG
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))]), {}
    if name == "logreg":
        return Pipeline(pre + [("clf", LogisticRegression(class_weight="balanced", max_iter=2000))]), \
            {"clf__C": [0.01, 0.1, 1.0]}
    if name == "svm_linear":
        base = LinearSVC(class_weight="balanced", dual="auto", max_iter=5000)
        return Pipeline(pre + [("clf", CalibratedClassifierCV(estimator=base, cv=3))]), \
            {"clf__estimator__C": [0.01, 0.1, 1.0]}
    if name == "svm_rbf":
        return Pipeline(pre + [("clf", SVC(kernel="rbf", probability=True, class_weight="balanced",
                                           random_state=seed))]), {"clf__C": [1.0, 10.0]}
    if name == "rf":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                        n_jobs=jobs, random_state=seed))]), \
            {"clf__max_depth": [6, 12], "clf__min_samples_leaf": [5, 20]}
    if name == "xgb":
        return Pipeline([("clf", XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8,
                                               colsample_bytree=0.8, tree_method="hist", n_jobs=jobs,
                                               random_state=seed, eval_metric="logloss"))]), \
            {"clf__max_depth": [3, 5]}
    raise ValueError(name)


def cap_windows(idx, subj, k, rng):
    """Keep at most k randomly chosen windows per participant (keeps training time manageable)."""
    if not k:
        return idx
    parts = []
    for s in np.unique(subj[idx]):
        ii = idx[subj[idx] == s]
        parts.append(rng.choice(ii, k, replace=False) if len(ii) > k else ii)
    return np.concatenate(parts)


def fit_predict(base, grid, Xtr, ytr, gtr, Xte, inner, jobs):
    est = clone(base)
    if grid:
        n_groups = len(np.unique(gtr))
        gs = GridSearchCV(est, grid, cv=GroupKFold(n_splits=max(2, min(inner, n_groups))),
                          scoring="balanced_accuracy", n_jobs=1, refit=True)
        gs.fit(Xtr, ytr, groups=gtr)
        est = gs.best_estimator_
    else:
        est.fit(Xtr, ytr)
    return est.predict_proba(Xte), est


def run_one(task, model, scheme, a, feats, subjects):
    df, classes = common.select_task(feats, task)
    df = df.merge(subjects[["subject", "age", "sex_num"]], on="subject", how="left")
    cols = ["age", "sex_num"] if model == "confound" else common.feature_columns(df, a.channels)
    X = df[cols].values.astype(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = df["group"].map({c: i for i, c in enumerate(classes)}).values
    subj = df["subject"].values
    subj_label = df.groupby("subject")["group"].first()
    base, grid = make_model(model, len(cols), a.seed, a.jobs)

    reps = 1 if scheme == "loso" else a.repeats
    rep_proba, win_bacc = [], []
    importance = np.zeros(len(cols))
    n_fits = 0
    for r in range(reps):
        rng = np.random.default_rng(a.seed + r)
        if scheme == "grouped":
            splits = StratifiedGroupKFold(n_splits=a.outer, shuffle=True, random_state=a.seed + r).split(X, y, subj)
        elif scheme == "loso":
            splits = LeaveOneGroupOut().split(X, y, subj)
        else:   # "leaky": random split of windows, so windows of one participant fall on both sides
            pool = cap_windows(np.arange(len(y)), subj, a.leaky_windows, rng)
            sk = StratifiedKFold(n_splits=a.outer, shuffle=True, random_state=a.seed + r)
            splits = ((pool[i], pool[j]) for i, j in sk.split(pool, y[pool]))
        P = np.full((len(y), len(classes)), np.nan)
        for tr, te in splits:
            tr = tr if scheme == "leaky" else cap_windows(tr, subj, a.train_windows, rng)
            proba, est = fit_predict(base, grid, X[tr], y[tr], subj[tr], X[te], a.inner, a.jobs)
            P[te] = proba
            n_fits += 1
            if model == "rf":
                importance += est.named_steps["clf"].feature_importances_
        ok = ~np.isnan(P[:, 0])
        win_bacc.append(balanced_accuracy_score(y[ok], P[ok].argmax(1)))
        rep_proba.append(common.aggregate_to_subjects(subj[ok], P[ok], classes))

    # participant-level metrics per repeat, then mean and SD over repeats
    per_rep = []
    for sp in rep_proba:
        per_rep.append(common.subject_metrics(subj_label.loc[sp.index].values, sp, classes))
    per_rep = pd.DataFrame(per_rep)
    avg = sum(rep_proba) / len(rep_proba)                       # mean probability over repeats
    y_true = subj_label.loc[avg.index].values
    ci = common.bootstrap_ci(y_true, avg, classes, n_boot=a.bootstrap, seed=a.seed)

    row = {"task": task, "model": model, "scheme": scheme, "channels": a.channels, "n_subjects": len(avg),
           "n_repeats": reps, "n_fits": n_fits, "window_bacc": float(np.mean(win_bacc))}
    for m in per_rep.columns:
        row[f"{m}_mean"], row[f"{m}_sd"] = per_rep[m].mean(), per_rep[m].std(ddof=0)
    for m, (lo, hi) in ci.items():
        row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi

    out = Path(a.out)
    pred = avg.copy()
    pred.insert(0, "true", y_true)
    pred["pred"] = np.asarray(classes)[avg.values.argmax(1)]
    # share of repeats in which each participant was misclassified (shows who is repeatedly wrong)
    wrong = np.mean([np.asarray(classes)[sp.loc[avg.index].values.argmax(1)] != y_true for sp in rep_proba], axis=0)
    pred["error_rate_over_repeats"] = wrong
    pred.to_csv(out / f"predictions_{scheme}_{a.channels}ch_{task}_{model}.csv")
    if model == "rf" and importance.any():
        imp = pd.Series(importance / max(n_fits, 1), index=cols).sort_values(ascending=False).head(30)
        imp.to_csv(out / f"importance_rf_{scheme}_{a.channels}ch_{task}.csv", header=["impurity_importance"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default=None, help="results folder (default: <work>/results)")
    ap.add_argument("--scheme", choices=["grouped", "loso", "leaky", "both"], default="grouped")
    ap.add_argument("--tasks", nargs="+", default=list(C.TASKS))
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--channels", choices=["all", "8", "4"], default="all")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--outer", type=int, default=5, help="outer folds")
    ap.add_argument("--inner", type=int, default=3, help="inner folds for hyper-parameter tuning")
    ap.add_argument("--train-windows", type=int, default=100, help="max training windows per participant")
    ap.add_argument("--leaky-windows", type=int, default=150, help="windows per participant in the leaky split")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    a.out = a.out or f"{a.work}/results"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    feats, subjects = common.load_data(a.work)
    models = [m for m in a.models if m != "xgb" or HAS_XGB]
    if "xgb" in a.models and not HAS_XGB:
        print("xgboost is not installed: skipping the xgb model")
    schemes = ["grouped", "leaky"] if a.scheme == "both" else [a.scheme]

    rows, t0 = [], time.time()
    for scheme in schemes:
        for task in a.tasks:
            for model in models:
                row = run_one(task, model, scheme, a, feats, subjects)
                rows.append(row)
                print(f"[{time.time() - t0:6.0f}s] {scheme:7s} {task:10s} {model:10s} "
                      f"subject BAcc={row['bacc_mean']:.3f}  AUROC={row.get('auroc_mean', float('nan')):.3f}  "
                      f"window BAcc={row['window_bacc']:.3f}")
        res = pd.DataFrame([r for r in rows if r["scheme"] == scheme])
        res.to_csv(Path(a.out) / f"summary_{scheme}_{a.channels}ch.csv", index=False)

    if a.scheme == "both":
        res = pd.DataFrame(rows)
        g = res[res.scheme == "grouped"].set_index(["task", "model"])
        l = res[res.scheme == "leaky"].set_index(["task", "model"])
        cmp_ = pd.DataFrame({"window_bacc_patientwise": g["window_bacc"], "window_bacc_leaky": l["window_bacc"]})
        cmp_["inflation"] = cmp_["window_bacc_leaky"] - cmp_["window_bacc_patientwise"]
        cmp_.to_csv(Path(a.out) / "leakage_comparison.csv")
        print("\nLeakage comparison (window-level balanced accuracy):")
        print(cmp_.round(3))


if __name__ == "__main__":
    main()

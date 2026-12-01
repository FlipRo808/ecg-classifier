"""Baseline: hand-crafted features + gradient boosting (no GPU needed).

    python train_baseline.py --data-dir data/ptb-xl --task diagnostic
    python train_baseline.py --data-dir data/ptb-xl --task rhythm
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier

from ecg.data import load_ptbxl
from ecg.features import extract_all
from ecg.metrics import plot_roc, print_report, report, save_report, tune_thresholds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--task", choices=["diagnostic", "rhythm"], default="diagnostic")
    p.add_argument("--sr", type=int, default=100, choices=[100, 500])
    p.add_argument("--out", default="runs")
    args = p.parse_args()

    out = Path(args.out) / f"baseline_{args.task}"
    out.mkdir(parents=True, exist_ok=True)

    d = load_ptbxl(args.data_dir, task=args.task, sr=args.sr)
    classes = d["classes"]
    print(f"Task: {args.task}  classes: {classes}")

    t0 = time.time()
    feats = {s: extract_all(d[s][0], fs=args.sr) for s in ("train", "val", "test")}
    print(f"Feature extraction: {time.time() - t0:.0f}s, {feats['train'].shape[1]} features per ECG")

    model = OneVsRestClassifier(
        HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                       random_state=0),
        n_jobs=-1,
    )
    model.fit(feats["train"], d["train"][1])

    val_prob = model.predict_proba(feats["val"])
    thresholds = tune_thresholds(d["val"][1], val_prob)

    test_prob = model.predict_proba(feats["test"])
    rep = report(d["test"][1], test_prob, classes, thresholds)
    print_report(rep, f"Baseline ({args.task}) - test fold 10")

    save_report(rep, out / "metrics.json")
    plot_roc(d["test"][1], test_prob, classes, out / "roc.png", f"Baseline - {args.task}")
    joblib.dump({"model": model, "classes": classes, "thresholds": thresholds}, out / "model.joblib")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()

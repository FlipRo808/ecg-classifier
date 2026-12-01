"""Quick check that the feature + baseline + metrics pipeline runs end to end,
using fake ECGs (regular vs. irregular heartbeat). No dataset download needed.

    python -m tests.smoke_test
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier

from ecg.features import extract_all
from ecg.metrics import print_report, report, tune_thresholds

FS, SECONDS = 100, 10
rng = np.random.default_rng(0)


def fake_ecg(irregular, wide_qrs):
    t = np.arange(FS * SECONDS) / FS
    sig = np.zeros_like(t)
    beat, rr = 0.3, 0.8 if not irregular else None
    while beat < SECONDS:
        width = 0.05 if wide_qrs else 0.02
        sig += np.exp(-((t - beat) ** 2) / (2 * width ** 2))
        sig += 0.25 * np.exp(-((t - beat - 0.25) ** 2) / (2 * 0.04 ** 2))  # T wave
        beat += rr if rr else rng.uniform(0.4, 1.2)
    leads = np.stack([sig * rng.uniform(0.5, 1.5) for _ in range(12)], axis=1)
    return leads + 0.05 * rng.standard_normal(leads.shape)


def make_set(n):
    y = rng.integers(0, 2, size=(n, 2)).astype(np.float32)  # [AFIB-like, wide-QRS]
    X = np.stack([fake_ecg(bool(a), bool(b)) for a, b in y])
    return X, y


if __name__ == "__main__":
    (Xtr, ytr), (Xva, yva), (Xte, yte) = make_set(300), make_set(100), make_set(100)
    Ftr, Fva, Fte = extract_all(Xtr, FS), extract_all(Xva, FS), extract_all(Xte, FS)
    model = OneVsRestClassifier(HistGradientBoostingClassifier(max_iter=100)).fit(Ftr, ytr)
    th = tune_thresholds(yva, model.predict_proba(Fva))
    rep = report(yte, model.predict_proba(Fte), ["IRREG", "WIDEQRS"], th)
    print_report(rep, "Smoke test on synthetic ECGs")
    assert rep["macro_auc"] > 0.9, "pipeline is broken - synthetic task should be easy"
    print("\nOK")

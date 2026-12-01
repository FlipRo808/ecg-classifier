"""Scoring for multi-label ECG classification."""
import json

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def macro_auc(y_true, y_prob):
    aucs = [roc_auc_score(y_true[:, k], y_prob[:, k])
            for k in range(y_true.shape[1]) if 0 < y_true[:, k].sum() < len(y_true)]
    return float(np.mean(aucs))


def tune_thresholds(y_true, y_prob):
    """Pick the cutoff per class that gives the best F1 on the validation set."""
    grid = np.linspace(0.05, 0.95, 19)
    best = []
    for k in range(y_true.shape[1]):
        scores = [f1_score(y_true[:, k], y_prob[:, k] >= t, zero_division=0) for t in grid]
        best.append(float(grid[int(np.argmax(scores))]))
    return np.array(best)


def report(y_true, y_prob, classes, thresholds):
    y_pred = y_prob >= thresholds
    per_class = {}
    for k, name in enumerate(classes):
        has_both = 0 < y_true[:, k].sum() < len(y_true)
        per_class[name] = {
            "auc": round(float(roc_auc_score(y_true[:, k], y_prob[:, k])), 4) if has_both else None,
            "f1": round(float(f1_score(y_true[:, k], y_pred[:, k], zero_division=0)), 4),
            "threshold": round(float(thresholds[k]), 2),
            "n_positive": int(y_true[:, k].sum()),
        }
    return {
        "macro_auc": round(macro_auc(y_true, y_prob), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class": per_class,
    }


def print_report(rep, title="Test results"):
    print(f"\n{title}")
    print(f"  macro AUC: {rep['macro_auc']:.4f}   macro F1: {rep['macro_f1']:.4f}")
    print(f"  {'class':<8}{'AUC':>8}{'F1':>8}{'n':>7}")
    for name, m in rep["per_class"].items():
        auc = f"{m['auc']:.3f}" if m["auc"] is not None else "  n/a"
        print(f"  {name:<8}{auc:>8}{m['f1']:>8.3f}{m['n_positive']:>7}")


def save_report(rep, path):
    with open(path, "w") as f:
        json.dump(rep, f, indent=2)


def plot_roc(y_true, y_prob, classes, path, title="ROC curves"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    for k, name in enumerate(classes):
        if not 0 < y_true[:, k].sum() < len(y_true):
            continue
        fpr, tpr, _ = roc_curve(y_true[:, k], y_prob[:, k])
        auc = roc_auc_score(y_true[:, k], y_prob[:, k])
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

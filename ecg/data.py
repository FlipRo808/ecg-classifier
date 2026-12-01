"""Loading PTB-XL: metadata, labels, raw 12-lead signals, and the official train/val/test split."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

# The 5 diagnostic "superclasses" PTB-XL groups its 71 statements into.
#   NORM = normal ECG, MI = myocardial infarction (heart attack),
#   STTC = ST/T-wave changes (ischemia etc.), CD = conduction disturbance (blocks),
#   HYP = hypertrophy
DIAG_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_metadata(root):
    """Read ptbxl_database.csv + scp_statements.csv and parse the label dicts."""
    root = Path(root)
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    stmts = pd.read_csv(root / "scp_statements.csv", index_col=0)
    return df, stmts


def add_labels(df, stmts):
    """Add two list columns: 'diagnostic' (superclasses) and 'rhythm' (rhythm codes)."""
    diag = stmts[stmts["diagnostic"] == 1]
    rhythm_codes = set(stmts[stmts["rhythm"] == 1].index)

    def to_diag(codes):
        return sorted({diag.loc[c, "diagnostic_class"] for c in codes if c in diag.index})

    def to_rhythm(codes):
        return sorted(c for c in codes if c in rhythm_codes)

    df = df.copy()
    df["diagnostic"] = df["scp_codes"].apply(to_diag)
    df["rhythm"] = df["scp_codes"].apply(to_rhythm)
    return df


def pick_classes(df, task, min_count=50):
    """Diagnostic task uses the fixed 5 superclasses. Rhythm task keeps every
    rhythm code with at least min_count examples in the training folds."""
    if task == "diagnostic":
        return DIAG_CLASSES
    train = df[df["strat_fold"] <= 8]
    counts = pd.Series([c for codes in train["rhythm"] for c in codes]).value_counts()
    return sorted(counts[counts >= min_count].index.tolist())


def binarize(label_lists, classes):
    idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(label_lists), len(classes)), dtype=np.float32)
    for row, labels in enumerate(label_lists):
        for c in labels:
            if c in idx:
                y[row, idx[c]] = 1.0
    return y


def load_signals(df, root, sr=100, cache_dir="cache"):
    """Load every record as an array of shape (n_records, n_samples, 12).
    First run reads ~22k WFDB files (a few minutes); after that it loads a cached .npy."""
    cache = Path(cache_dir) / f"ptbxl_signals_{sr}hz.npy"
    ids_file = Path(cache_dir) / f"ptbxl_ids_{sr}hz.npy"
    if cache.exists() and ids_file.exists():
        X = np.load(cache, mmap_mode="r")
        ids = np.load(ids_file)
        pos = pd.Series(np.arange(len(ids)), index=ids)
        return np.asarray(X[pos.loc[df.index].values])

    import wfdb  # only needed the first time

    root = Path(root)
    col = "filename_lr" if sr == 100 else "filename_hr"
    X = np.stack(
        [wfdb.rdsamp(str(root / f))[0].astype(np.float32) for f in df[col]]
    )
    X = np.nan_to_num(X)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    np.save(ids_file, df.index.values)
    return X


def load_ptbxl(root, task="diagnostic", sr=100, cache_dir="cache", min_count=50):
    """One call that returns everything needed for training.

    Uses the split the dataset authors recommend: folds 1-8 train, fold 9 validation,
    fold 10 test (folds 9-10 were checked by a cardiologist and are patient-separated).
    """
    df, stmts = load_metadata(root)
    df = add_labels(df, stmts)
    X_all = load_signals(df, root, sr=sr, cache_dir=cache_dir)

    classes = pick_classes(df, task, min_count)
    y_all = binarize(df[task], classes)

    # Drop ECGs that have no label for this task
    keep = y_all.sum(axis=1) > 0
    df, X_all, y_all = df[keep], X_all[keep], y_all[keep]

    folds = df["strat_fold"].values
    split = {
        "train": folds <= 8,
        "val": folds == 9,
        "test": folds == 10,
    }
    out = {name: (X_all[m], y_all[m]) for name, m in split.items()}
    out["classes"] = classes
    out["ecg_ids"] = {name: df.index.values[m] for name, m in split.items()}
    return out


def standardize(train, *others):
    """Per-lead z-score using training-set statistics only (no test leakage)."""
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = train.std(axis=(0, 1), keepdims=True) + 1e-6
    return [(a - mean) / std for a in (train, *others)], (mean, std)

"""Deep learning model: 1D ResNet trained on the raw 12-lead signal.

    python train_cnn.py --data-dir data/ptb-xl --task diagnostic
    python train_cnn.py --data-dir data/ptb-xl --task rhythm --epochs 40

Runs on CPU, but a GPU (or free Google Colab GPU) makes it ~20x faster.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ecg.data import load_ptbxl, standardize
from ecg.metrics import macro_auc, plot_roc, print_report, report, save_report, tune_thresholds
from ecg.model import ECGResNet


def to_loader(X, y, batch, shuffle):
    # (n, samples, leads) -> (n, leads, samples) for Conv1d
    X = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).float()
    return DataLoader(TensorDataset(X, torch.from_numpy(y)), batch_size=batch, shuffle=shuffle)


def augment(x):
    """Light augmentation: random gain per lead, a little noise, and a random time shift."""
    gain = 1 + 0.1 * torch.randn(x.size(0), x.size(1), 1, device=x.device)
    x = x * gain + 0.02 * torch.randn_like(x)
    shift = int(torch.randint(-50, 51, (1,)))
    return torch.roll(x, shifts=shift, dims=-1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = [torch.sigmoid(model(xb.to(device))).cpu() for xb, _ in loader]
    return torch.cat(probs).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--task", choices=["diagnostic", "rhythm"], default="diagnostic")
    p.add_argument("--sr", type=int, default=100, choices=[100, 500])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="runs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(args.out) / f"cnn_{args.task}"
    out.mkdir(parents=True, exist_ok=True)

    d = load_ptbxl(args.data_dir, task=args.task, sr=args.sr)
    classes = d["classes"]
    (X_tr, X_va, X_te), (mean, std) = standardize(d["train"][0], d["val"][0], d["test"][0])
    y_tr, y_va, y_te = d["train"][1], d["val"][1], d["test"][1]
    print(f"Task: {args.task} | classes: {classes} | train/val/test: {len(X_tr)}/{len(X_va)}/{len(X_te)} | device: {device}")

    train_dl = to_loader(X_tr, y_tr, args.batch, True)
    val_dl = to_loader(X_va, y_va, 256, False)
    test_dl = to_loader(X_te, y_te, 256, False)

    model = ECGResNet(n_classes=len(classes)).to(device)
    # Rare classes get a bigger loss weight so the model doesn't just ignore them
    pos = y_tr.sum(0)
    pos_weight = torch.tensor(np.clip((len(y_tr) - pos) / np.maximum(pos, 1), 1, 20) ** 0.5).float().to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))

    best_auc, history = 0.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for xb, yb in train_dl:
            xb, yb = augment(xb.to(device)), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(xb)
        val_auc = macro_auc(y_va, predict(model, val_dl, device))
        history.append({"epoch": epoch, "loss": running / len(X_tr), "val_auc": val_auc})
        flag = ""
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), out / "best.pt")
            flag = "  <- best"
        print(f"epoch {epoch:2d}  loss {running / len(X_tr):.4f}  val AUC {val_auc:.4f}  ({time.time() - t0:.0f}s){flag}")

    # Final evaluation with the best checkpoint
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    thresholds = tune_thresholds(y_va, predict(model, val_dl, device))
    test_prob = predict(model, test_dl, device)
    rep = report(y_te, test_prob, classes, thresholds)
    print_report(rep, f"1D ResNet ({args.task}) - test fold 10")

    save_report(rep, out / "metrics.json")
    plot_roc(y_te, test_prob, classes, out / "roc.png", f"1D ResNet - {args.task}")
    np.savez(out / "preprocess.npz", mean=mean, std=std, thresholds=thresholds,
             classes=np.array(classes), sr=args.sr)
    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved model, metrics and ROC plot to {out}/")


if __name__ == "__main__":
    main()

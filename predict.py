"""Run a trained model on one ECG record (WFDB format: a .hea + .dat pair).

    python predict.py --run runs/cnn_diagnostic --record data/ptb-xl/records100/00000/00001_lr
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import wfdb

from ecg.model import ECGResNet

NAMES = {
    "NORM": "Normal ECG", "MI": "Myocardial infarction (heart attack)",
    "STTC": "ST/T change", "CD": "Conduction disturbance", "HYP": "Hypertrophy",
    "SR": "Sinus rhythm", "AFIB": "Atrial fibrillation", "STACH": "Sinus tachycardia",
    "SBRAD": "Sinus bradycardia", "SARRH": "Sinus arrhythmia", "PACE": "Paced rhythm",
    "SVARR": "Supraventricular arrhythmia", "BIGU": "Bigeminy", "AFLT": "Atrial flutter",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="folder made by train_cnn.py")
    p.add_argument("--record", required=True, help="path to the record without extension")
    args = p.parse_args()

    run = Path(args.run)
    pre = np.load(run / "preprocess.npz")
    classes = [str(c) for c in pre["classes"]]

    signal, meta = wfdb.rdsamp(args.record)
    if meta["fs"] != int(pre["sr"]):
        raise SystemExit(f"Record is {meta['fs']} Hz but the model was trained on {int(pre['sr'])} Hz")
    x = (np.nan_to_num(signal.astype(np.float32))[None] - pre["mean"]) / pre["std"]
    x = torch.from_numpy(x.transpose(0, 2, 1).copy()).float()

    model = ECGResNet(n_classes=len(classes))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0].numpy()

    print(f"\n{Path(args.record).name}")
    for c, pr, t in sorted(zip(classes, prob, pre["thresholds"]), key=lambda r: -r[1]):
        mark = "POSITIVE" if pr >= t else ""
        print(f"  {NAMES.get(c, c):<38} {pr:6.1%}  {mark}")


if __name__ == "__main__":
    main()

# ECG Heart Disease Classifier

Machine learning models that read a 12-lead ECG and flag heart attacks (MI), other diagnostic problems, and arrhythmias like AFib. Trained and tested on **PTB-XL**, a public dataset of 21,799 real 10-second 12-lead ECGs from 18,869 patients, labeled by cardiologists.

I work in a cath lab, so I look at a lot of these strips. I wanted to see how well a model could pick up the same things we watch for every day, and to build something real for my CS portfolio while I'm at it.

## What it predicts

There are two separate tasks. Each one is **multi-label**, so one ECG can have more than one finding (an old MI *and* a bundle branch block, for example).

**Diagnostic task** (5 classes)

| Label | Meaning |
|-------|---------|
| NORM | Normal ECG |
| MI | Myocardial infarction (heart attack) |
| STTC | ST/T-wave changes (ischemia, strain, etc.) |
| CD | Conduction disturbance (bundle branch blocks, AV blocks, fascicular blocks) |
| HYP | Hypertrophy (LVH, RVH, atrial enlargement) |

**Rhythm task**: every rhythm label with at least 50 training examples. That works out to sinus rhythm, AFib, sinus tach, sinus brady, sinus arrhythmia, paced rhythm, SVT-type arrhythmias, bigeminy and atrial flutter.

## Two models

1. **Baseline: hand-crafted features + gradient boosting.** For each ECG I pull out heart rate and R-R interval irregularity from lead II, plus amplitude, shape and frequency stats from all 12 leads (about 150 numbers total). A gradient-boosted tree model learns from those. It's fast, runs on any laptop, and is easy to explain.
2. **1D ResNet (deep learning).** A convolutional neural network that reads the raw voltage signal from all 12 leads directly and learns its own features. This is the type of model used in published PTB-XL benchmarks, and it beat the baseline on both tasks.

## Project layout

```
ecg/
  data.py        loads PTB-XL, builds labels, official train/val/test split
  features.py    R-peak detection + feature extraction for the baseline
  model.py       1D ResNet
  metrics.py     AUC, F1, threshold tuning, ROC plots
train_baseline.py
train_cnn.py
predict.py       run a trained model on a single ECG
tests/smoke_test.py   checks the pipeline on fake ECGs (no download needed)
```

## How to run it

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Download PTB-XL (about 3 GB)

```bash
mkdir -p data/ptb-xl && cd data/ptb-xl
wget -r -N -c -np -nH --cut-dirs=3 https://physionet.org/files/ptb-xl/1.0.3/
cd ../..
```

You can also grab the ZIP from the [PTB-XL page on PhysioNet](https://physionet.org/content/ptb-xl/). The folder should end up with `ptbxl_database.csv`, `scp_statements.csv`, `records100/` and `records500/`.

### 3. Train

```bash
# quick sanity check, no data needed
python -m tests.smoke_test

# baseline (CPU, ~10 minutes)
python train_baseline.py --data-dir data/ptb-xl --task diagnostic
python train_baseline.py --data-dir data/ptb-xl --task rhythm

# deep learning model (GPU recommended; free Colab GPU works fine)
python train_cnn.py --data-dir data/ptb-xl --task diagnostic --epochs 30
python train_cnn.py --data-dir data/ptb-xl --task rhythm --epochs 30
```

The first run reads all 21,799 records and caches them as one `.npy` file in `cache/`, so later runs start in seconds.

Each run saves `metrics.json`, `roc.png` and the trained model to `runs/<model>_<task>/`.

### 4. Classify a single ECG

```bash
python predict.py --run runs/cnn_diagnostic --record data/ptb-xl/records100/21000/21837_lr
```

Example output format:

```
21837_lr
  Myocardial infarction (heart attack)    91.2%  POSITIVE
  Conduction disturbance                  64.0%  POSITIVE
  Normal ECG                               2.1%
  ...
```

## How it's evaluated

- **Split:** I use the split the dataset authors recommend. Folds 1-8 for training, fold 9 for validation, fold 10 for the final test. Every ECG from a given patient stays in one fold, so the model is never tested on someone it already saw. Folds 9 and 10 were also double-checked by a cardiologist.
- **Main metric:** macro ROC-AUC, the average AUC across all classes. That's the standard metric for PTB-XL, so results can be compared with papers.
- **F1 scores:** the yes/no cutoff for each class is tuned on the validation fold. The test fold is never used for tuning.
- **No leakage:** signal normalization uses training-set statistics only.

For reference, the PTB-XL benchmark paper (Strodthoff et al., 2020) reports macro AUCs around **0.93** for the diagnostic superclasses and around **0.95+** for rhythm using ResNet-style models. That's the target to aim for.

## Results

All scores are on the held-out test fold (fold 10), which the models never saw during training or tuning. I trained everything on a free Google Colab T4 GPU. Each neural network took about 10 minutes (30 epochs).

| Model | Task | Macro AUC | Macro F1 |
|-------|------|-----------|----------|
| Feature baseline | Diagnostic (5 classes) | 0.887 | 0.686 |
| **1D ResNet** | **Diagnostic (5 classes)** | **0.926** | **0.750** |
| Feature baseline | Rhythm (9 classes) | 0.919 | 0.621 |
| **1D ResNet** | **Rhythm (9 classes)** | **0.959** | **0.691** |

The ResNet's 0.926 on the diagnostic task is right in line with the ~0.93 published for ResNet-style models in the PTB-XL benchmark paper.

**Diagnostic task, per class (test fold, 1D ResNet vs baseline AUC)**

| Class | ResNet AUC | ResNet F1 | Baseline AUC | Test ECGs |
|-------|-----------|-----------|--------------|-----------|
| NORM (normal) | 0.949 | 0.863 | 0.915 | 963 |
| MI (heart attack) | 0.922 | 0.736 | 0.855 | 550 |
| STTC (ST/T change) | 0.935 | 0.775 | 0.908 | 521 |
| CD (conduction) | 0.919 | 0.771 | 0.875 | 496 |
| HYP (hypertrophy) | 0.905 | 0.604 | 0.884 | 262 |

**Rhythm task, per class**

| Class | ResNet AUC | ResNet F1 | Baseline AUC | Test ECGs |
|-------|-----------|-----------|--------------|-----------|
| AFIB (atrial fibrillation) | 0.989 | 0.900 | 0.981 | 152 |
| AFLT (atrial flutter) | 0.909 | 0.769 | 0.861 | 7 |
| BIGU (bigeminy) | 0.981 | 0.333 | 0.973 | 8 |
| PACE (paced) | 0.945 | 0.775 | 0.947 | 28 |
| SARRH (sinus arrhythmia) | 0.956 | 0.555 | 0.965 | 77 |
| SBRAD (sinus brady) | 0.966 | 0.604 | 0.953 | 64 |
| SR (sinus rhythm) | 0.958 | 0.955 | 0.933 | 1674 |
| STACH (sinus tach) | 0.996 | 0.909 | 0.996 | 82 |
| SVARR (supraventricular arrhythmia) | 0.931 | 0.414 | 0.666 | 14 |

**What I took from this**

- The neural network beat the hand-made features on every diagnostic class. The biggest jump was MI (0.855 to 0.922), probably because MI shows up as small shape changes in specific leads (Q waves, ST changes) that the CNN learns directly.
- The simple R-R irregularity features already do great on AFib (0.981), which makes sense because AFib is "irregularly irregular." The CNN still pushed AFib F1 from 0.77 to 0.90.
- The rare rhythms (flutter, bigeminy, SVARR) have under 15 test examples each, so their F1 scores swing a lot and shouldn't be over-read.
- On the diagnostic task the validation AUC peaked around epoch 20 and the training loss kept dropping after that, so the model was starting to overfit. Saving the best checkpoint by validation AUC handles that.

Run the scripts to regenerate ROC curves in `runs/*/roc.png`.

## Limitations

- This is a learning project. **It is not a medical device** and shouldn't be used for patient care.
- PTB-XL comes from one German device manufacturer and was recorded between 1989 and 1996. A model trained on it might not transfer to other machines or patient populations.
- "MI" in PTB-XL includes old infarcts as well as acute ones, so this is not a STEMI detector.
- Some labels in PTB-XL are less reliable than others. Folds 9 and 10 are the cleanest.

## Ideas for next steps

- Train on the 500 Hz signals (`--sr 500`) and compare the results
- Use Grad-CAM saliency maps to show which part of the strip drove a prediction
- Test on a different dataset (like the Chapman-Shaoxing ECGs) to check generalization
- Classify all 71 individual statements instead of the 5 superclasses

## Data citation

Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). *PTB-XL, a large publicly available electrocardiography dataset* (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45

Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2020). Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics.*

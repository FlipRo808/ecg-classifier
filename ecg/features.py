"""Hand-crafted ECG features for the classic-ML baseline.

The idea: turn each 10-second, 12-lead ECG into ~150 numbers a gradient-boosting
model can use. Rhythm problems (like AFib) mostly show up in the R-R intervals,
so lead II gets beat detection; everything else comes from per-lead stats.
"""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import kurtosis, skew


def bandpass(x, fs, low=0.5, high=40.0):
    high = min(high, 0.45 * fs)
    b, a = butter(3, [low / (fs / 2), high / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=0)


def detect_r_peaks(lead, fs):
    """Simple R-peak finder: band-pass, square the slope, then pick peaks
    at least 250 ms apart (max ~240 bpm)."""
    energy = np.gradient(lead) ** 2
    if energy.max() <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(energy, distance=int(0.25 * fs), height=0.3 * np.percentile(energy, 99))
    return peaks


def rhythm_features(lead_ii, fs):
    peaks = detect_r_peaks(lead_ii, fs)
    if len(peaks) < 3:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(len(peaks))]
    rr = np.diff(peaks) / fs  # seconds between beats
    drr = np.diff(rr)
    hr = 60.0 / rr.mean()
    return [
        hr,
        rr.mean(),
        rr.std(),
        rr.std() / rr.mean(),                       # irregularity (high in AFib)
        np.sqrt(np.mean(drr ** 2)) if len(drr) else 0.0,  # RMSSD
        np.mean(np.abs(drr) > 0.05) if len(drr) else 0.0,  # share of big beat-to-beat jumps
        float(len(peaks)),
    ]


def lead_features(lead, fs):
    spec = np.abs(np.fft.rfft(lead)) ** 2
    freqs = np.fft.rfftfreq(len(lead), 1 / fs)
    total = spec.sum() + 1e-9
    bands = [(0.5, 5), (5, 15), (15, 40)]
    band_power = [spec[(freqs >= lo) & (freqs < hi)].sum() / total for lo, hi in bands]
    return [
        lead.mean(), lead.std(), lead.min(), lead.max(),
        np.percentile(lead, 5), np.percentile(lead, 95),
        skew(lead), kurtosis(lead),
        *band_power,
    ]


def extract_features(signal, fs=100):
    """signal: (n_samples, 12) -> 1D feature vector."""
    clean = bandpass(signal, fs)
    feats = rhythm_features(clean[:, 1], fs)  # lead II
    for i in range(clean.shape[1]):
        feats.extend(lead_features(clean[:, i], fs))
    return np.nan_to_num(np.asarray(feats, dtype=np.float32))


def extract_all(X, fs=100):
    return np.stack([extract_features(x, fs) for x in X])

"""Loading of ds004504, windowing, and a small synthetic-data generator for smoke tests."""
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config as C


# ----------------------------------------------------------------------------------------------
# Real data (OpenNeuro ds004504, BIDS)
# ----------------------------------------------------------------------------------------------
def load_participants(data_dir):
    """Read participants.tsv (columns: participant_id, Gender, Age, Group, MMSE)."""
    df = pd.read_csv(Path(data_dir) / "participants.tsv", sep="\t")
    out = pd.DataFrame({
        "subject": df["participant_id"],
        "sex": df["Gender"],
        "age": df["Age"],
        "group": df["Group"].map(C.LABELS),
        "mmse": df["MMSE"],      # kept for describing the cohort only; never used as a model input
    })
    return out


def find_set_file(data_dir, subject, use_derivatives=True):
    root = Path(data_dir) / "derivatives" / subject / "eeg" if use_derivatives else Path(data_dir) / subject / "eeg"
    files = sorted(root.glob("*_eeg.set"))
    if not files:
        raise FileNotFoundError(f"No .set file found for {subject} in {root}")
    return files[0]


def clean_raw(raw):
    """Minimal cleaning for raw recordings: zero-phase FIR band-pass 0.5-45 Hz (this also removes 50/60 Hz mains),
    average reference, and ICA-based removal of eye-related components found from the frontal channels.
    No diagnostic labels are used."""
    import mne

    raw.filter(0.5, 45.0, fir_design="firwin", phase="zero", verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    ica = mne.preprocessing.ICA(n_components=0.99, method="fastica", random_state=C.RANDOM_SEED, max_iter="auto")
    ica.fit(raw, verbose="ERROR")
    frontal = [c for c in ("Fp1", "Fp2") if c in raw.ch_names]
    bad, _ = ica.find_bads_eog(raw, ch_name=frontal, verbose="ERROR")
    ica.exclude = bad
    ica.apply(raw, verbose="ERROR")
    return raw


def load_signal(set_path, clean=False):
    """Return (data[n_ch, n_samples] in microvolts at C.FS Hz, channel names in C.CHANNELS order).
    Set clean=True for raw (not yet preprocessed) recordings."""
    import mne  # imported here so the synthetic smoke test does not need MNE

    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    names = {}
    for ch in raw.ch_names:
        key = C.ALIASES.get(ch, ch)
        for target in C.CHANNELS:
            if key.lower() == target.lower():
                names[target] = ch
    missing = [c for c in C.CHANNELS if c not in names]
    if missing:
        raise ValueError(f"{set_path}: missing channels {missing}")
    raw.pick([names[c] for c in C.CHANNELS])
    if clean:
        raw = clean_raw(raw)
    if abs(raw.info["sfreq"] - C.FS) > 1e-6:
        raw.resample(C.FS, verbose="ERROR")
    return raw.get_data() * 1e6, list(C.CHANNELS)


# ----------------------------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------------------------
def window_starts(n_samples):
    return np.arange(0, n_samples - C.WIN + 1, C.STEP)


def cut_windows(x):
    """x[n_ch, n_samples] -> windows[n_win, n_ch, WIN]."""
    w = sliding_window_view(x, C.WIN, axis=1)[:, ::C.STEP, :]
    return np.ascontiguousarray(np.transpose(w, (1, 0, 2)))


# ----------------------------------------------------------------------------------------------
# Synthetic data (only for testing that the pipeline runs; it has no scientific meaning)
# ----------------------------------------------------------------------------------------------
def synthetic_dataset(n_per_group=6, minutes=1.5, seed=C.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    rows, signals = [], {}
    sid = 1
    for g, label in [("A", "AD"), ("F", "FTD"), ("C", "CN")]:
        for _ in range(n_per_group):
            sub = f"sub-{sid:03d}"
            sid += 1
            rows.append({"subject": sub, "sex": rng.choice(["F", "M"]), "age": int(rng.integers(55, 80)),
                         "group": label, "mmse": 30 if label == "CN" else int(rng.integers(14, 26))})
            signals[sub] = _synthetic_signal(label, int(minutes * 60 * C.FS), rng)
    return pd.DataFrame(rows), signals


def _synthetic_signal(label, n, rng):
    t = np.arange(n) / C.FS
    n_ch = len(C.CHANNELS)
    # 1/f background noise
    freqs = np.fft.rfftfreq(n, 1 / C.FS)
    amp = 1 / np.maximum(freqs, 0.5)
    x = np.stack([np.fft.irfft(amp * (rng.normal(size=freqs.size) + 1j * rng.normal(size=freqs.size)), n)
                  for _ in range(n_ch)])
    x = x / x.std(axis=1, keepdims=True) * 10
    # group-dependent oscillations: alpha weaker and theta stronger in dementia
    alpha_amp = {"CN": 8.0, "FTD": 5.5, "AD": 4.0}[label]
    theta_amp = {"CN": 2.0, "FTD": 3.5, "AD": 5.0}[label]
    f_alpha = 10.0 - (0.8 if label == "AD" else 0.3 if label == "FTD" else 0.0) + rng.normal(0, 0.2)
    shared_alpha = np.sin(2 * np.pi * f_alpha * t + rng.uniform(0, 6.28))
    shared_theta = np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 6.28))
    posterior = np.array([0.4 if c.startswith(("Fp", "F")) else 1.0 for c in C.CHANNELS])[:, None]
    x += alpha_amp * posterior * shared_alpha * rng.uniform(0.8, 1.2) + theta_amp * shared_theta
    return x

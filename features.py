"""Feature extraction for 4-second windows: spectral, connectivity (PLV / wPLI) and complexity features.

Input is one continuous recording x[n_ch, n_samples] sampled at C.FS Hz.
Output is a DataFrame with one row per window.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, welch

import config as C
import eeg_io

EPS = 1e-12


def _band_mask(freqs, lo, hi):
    return (freqs >= lo) & (freqs < hi)


def spectral_features(W):
    """W[n_win, n_ch, WIN] -> dict of arrays [n_win, n_ch]."""
    f, P = welch(W, fs=C.FS, window="hann", nperseg=C.WELCH_NPERSEG,
                 noverlap=C.WELCH_NPERSEG // 2, axis=-1)          # P[n_win, n_ch, n_freq]
    total = _band_mask(f, *C.TOTAL_BAND) | np.isclose(f, C.TOTAL_BAND[1])
    P_total = P[..., total].sum(-1) + EPS
    out = {}
    for name, (lo, hi) in C.BANDS.items():
        m = _band_mask(f, lo, hi)
        out[f"relpow_{name}"] = P[..., m].sum(-1) / P_total
    out["theta_alpha_ratio"] = out["relpow_theta"] / (out["relpow_alpha"] + EPS)

    m_alpha = _band_mask(f, *C.BANDS["alpha"])
    out["peak_alpha_freq"] = f[m_alpha][np.argmax(P[..., m_alpha], axis=-1)]

    Pn = P[..., total] / P_total[..., None]
    out["spectral_entropy"] = -(Pn * np.log2(Pn + EPS)).sum(-1) / np.log2(Pn.shape[-1])

    # aperiodic component: straight-line fit of log10(power) against log10(frequency)
    m_fit = (f >= C.APERIODIC_RANGE[0]) & (f <= C.APERIODIC_RANGE[1])
    X = np.column_stack([np.ones(m_fit.sum()), -np.log10(f[m_fit])])      # [offset, exponent]
    coef = np.linalg.pinv(X) @ np.log10(P[..., m_fit] + EPS).reshape(-1, m_fit.sum()).T
    out["aperiodic_offset"] = coef[0].reshape(P.shape[:2])
    out["aperiodic_exponent"] = coef[1].reshape(P.shape[:2])
    return out


def complexity_features(W):
    """Hjorth parameters, Katz fractal dimension and permutation entropy (order 3)."""
    out = {}
    dx = np.diff(W, axis=-1)
    ddx = np.diff(dx, axis=-1)
    v0, v1, v2 = W.var(-1) + EPS, dx.var(-1) + EPS, ddx.var(-1) + EPS
    mobility = np.sqrt(v1 / v0)
    out["hjorth_activity"] = np.log10(v0)                 # log scale, because raw variance is very skewed
    out["hjorth_mobility"] = mobility
    out["hjorth_complexity"] = np.sqrt(v2 / v1) / mobility

    n = W.shape[-1] - 1
    L = np.abs(dx).sum(-1) + EPS
    d = np.abs(W - W[..., :1]).max(-1) + EPS
    out["katz_fd"] = np.log10(n) / (np.log10(n) + np.log10(d / L))

    a, b, c = W[..., :-2], W[..., 1:-1], W[..., 2:]
    code = (a < b) * 4 + (b < c) * 2 + (a < c) * 1                    # ordinal pattern id (0..7)
    counts = np.stack([(code == k).sum(-1) for k in range(8)], axis=-1).astype(float)
    p = counts / counts.sum(-1, keepdims=True)
    out["perm_entropy"] = -(p * np.log(p + EPS)).sum(-1) / np.log(6)
    return out


def _region_index():
    return {r: [C.CHANNELS.index(c) for c in chans] for r, chans in C.REGIONS.items()}


def connectivity_features(x, starts):
    """Region-averaged PLV (and optionally wPLI) per band, computed from the continuous band-passed signal."""
    reg = _region_index()
    blocks = []
    names = list(reg)
    for i, r1 in enumerate(names):
        blocks.append((r1, r1))
        for r2 in names[i + 1:]:
            blocks.append((r1, r2))

    feats = {}
    for band, (lo, hi) in C.BANDS.items():
        sos = butter(4, [lo, hi], btype="bandpass", fs=C.FS, output="sos")
        z = hilbert(sosfiltfilt(sos, x, axis=1), axis=1)               # analytic signal [n_ch, n_samples]
        phase_unit = np.exp(1j * np.angle(z))
        for kind in C.CONNECTIVITY:
            mats = []
            for s in starts:
                if kind == "plv":
                    E = phase_unit[:, s:s + C.WIN]
                    M = np.abs(E @ E.conj().T) / C.WIN
                else:  # wpli from the instantaneous cross-spectrum
                    Z = z[:, s:s + C.WIN]
                    im = np.imag(Z[:, None, :] * np.conj(Z[None, :, :]))
                    M = np.abs(im.mean(-1)) / (np.abs(im).mean(-1) + EPS)
                mats.append(M)
            mats = np.stack(mats)                                       # [n_win, n_ch, n_ch]
            for r1, r2 in blocks:
                i1, i2 = reg[r1], reg[r2]
                sub = mats[:, i1][:, :, i2]
                if r1 == r2:
                    mask = ~np.eye(len(i1), dtype=bool)
                    vals = sub[:, mask].mean(-1) if mask.any() else np.full(len(mats), np.nan)
                else:
                    vals = sub.reshape(len(mats), -1).mean(-1)
                feats[f"conn_{kind}_{band}_{r1}-{r2}"] = vals
    return feats


def extract_features(x):
    """x[n_ch, n_samples] -> DataFrame (one row per window)."""
    starts = eeg_io.window_starts(x.shape[1])
    if len(starts) == 0:
        return pd.DataFrame()
    W = eeg_io.cut_windows(x)
    cols = {"win_start": starts}
    for group in (spectral_features(W), complexity_features(W)):
        for name, arr in group.items():
            for j, ch in enumerate(C.CHANNELS):
                cols[f"{name}__{ch}"] = arr[:, j]
    cols.update(connectivity_features(x, starts))
    return pd.DataFrame(cols)

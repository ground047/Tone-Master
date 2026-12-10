"""Performance-independent tone descriptors and the match loss.

Your DI is a different performance from the record, so we never compare
sample-by-sample. We compare things that describe the *tone* regardless of
which notes were played:

* ltas      - long-term average spectrum on 1/6-octave bands (EQ / amp / cab voicing)
* flatness  - how "filled in" the spectrum is between harmonics (amount of distortion)
* dynamics  - loud/quiet spread and crest factor (compression, amp sag, gain)
* gap_floor - how much energy remains between notes (reverb / delay wash)
* env_acf   - autocorrelation of the loudness envelope (delay repeats)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import welch

from . import SR

F_LO, F_HI = 50.0, 16_000.0


def band_centers(per_octave: int = 6) -> np.ndarray:
    n = int(np.floor(np.log2(F_HI / F_LO) * per_octave)) + 1
    return F_LO * 2 ** (np.arange(n) / per_octave)


def _band_average(freqs, psd, centers, per_octave):
    half = 2 ** (0.5 / per_octave)
    out = np.empty(len(centers))
    for i, c in enumerate(centers):
        m = (freqs >= c / half) & (freqs < c * half)
        out[i] = psd[m].mean() if m.any() else np.interp(c, freqs, psd)
    return out


def ltas_db(x: np.ndarray, sr: int = SR, per_octave: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Level-normalised long-term average spectrum in dB on log bands."""
    f, p = welch(x, sr, nperseg=8192, noverlap=6144)
    c = band_centers(per_octave)
    db = 10 * np.log10(_band_average(f, p, c, per_octave) + 1e-20)
    ref = (c >= 200) & (c <= 4000)
    return c, db - db[ref].mean()


def _frames(x, frame, hop):
    n = 1 + max(0, (len(x) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def flatness(x: np.ndarray, sr: int = SR) -> float:
    """Median spectral flatness (500 Hz - 6 kHz) over playing frames. Higher = more distortion."""
    fr = _frames(x, 4096, 1024) * np.hanning(4096)
    spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-20
    f = np.fft.rfftfreq(4096, 1 / sr)
    band = (f >= 500) & (f <= 6000)
    s = spec[:, band]
    e = s.mean(axis=1)
    live = e > np.percentile(e, 50)
    fl = np.exp(np.log(s[live]).mean(axis=1)) / s[live].mean(axis=1)
    return float(np.median(fl))


def env_db(x: np.ndarray, sr: int = SR, hop_s: float = 0.01) -> np.ndarray:
    hop = int(sr * hop_s)
    fr = _frames(x, hop * 2, hop)
    return 10 * np.log10(np.mean(fr**2, axis=1) + 1e-12)


def dynamics(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """[spread 90-50 pct (dB), spread 50-20 pct (dB), crest factor (dB)]."""
    e = env_db(x, sr)
    p20, p50, p90, p99 = np.percentile(e, [20, 50, 90, 99])
    crest = 20 * np.log10(np.max(np.abs(x)) / (np.sqrt(np.mean(x**2)) + 1e-12) + 1e-12)
    return np.array([p90 - p50, p50 - p20, crest])


def gap_floor(x: np.ndarray, sr: int = SR) -> float:
    """10th percentile of the envelope relative to 95th: reverb/delay fill the gaps."""
    e = env_db(x, sr)
    return float(np.percentile(e, 10) - np.percentile(e, 95))


def env_acf(x: np.ndarray, sr: int = SR, max_lag_s: float = 1.2) -> np.ndarray:
    """Normalised autocorrelation of the onset-free loudness envelope, lags 40 ms..max."""
    e = env_db(x, sr)
    e = np.maximum(e, np.percentile(e, 95) - 50)
    e = e - e.mean()
    n = len(e)
    spec = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    ac = ac / (ac[0] + 1e-12)
    lags = int(max_lag_s / 0.01)
    return ac[4:lags]


@dataclass
class Descriptor:
    bands: np.ndarray
    ltas: np.ndarray
    flatness: float
    dynamics: np.ndarray
    gap_floor: float
    env_acf: np.ndarray
    extras: dict = field(default_factory=dict)


def describe(x: np.ndarray, sr: int = SR) -> Descriptor:
    b, l = ltas_db(x, sr)
    return Descriptor(b, l, flatness(x, sr), dynamics(x, sr), gap_floor(x, sr), env_acf(x, sr))


# --- loss -----------------------------------------------------------------

WEIGHTS = dict(ltas=1.0, flatness=40.0, dynamics=0.25, gap=0.1, acf=4.0)


def smooth_bands(db: np.ndarray, width: int = 2) -> np.ndarray:
    k = np.hanning(2 * width + 3)[1:-1]
    k /= k.sum()
    pad = np.pad(db, width, mode="edge")
    return np.convolve(pad, k, mode="valid")


def loss_terms(a: Descriptor, ref: Descriptor, eq_corrected: bool = False) -> dict:
    """Distance of candidate `a` from reference. If eq_corrected, the LTAS term
    only scores what a smooth EQ could NOT fix (the fine voicing of amp/cab)."""
    d = a.ltas - ref.ltas
    if eq_corrected:
        d = d - smooth_bands(d, 3)
    return dict(
        ltas=float(np.mean(np.abs(d))),
        flatness=abs(a.flatness - ref.flatness),
        dynamics=float(np.sum(np.abs(a.dynamics - ref.dynamics))),
        gap=abs(a.gap_floor - ref.gap_floor),
        acf=float(np.mean(np.abs(a.env_acf - ref.env_acf))),
    )


def total(terms: dict, weights: dict | None = None) -> float:
    w = WEIGHTS if weights is None else weights
    return float(sum(w[k] * v for k, v in terms.items() if k in w))

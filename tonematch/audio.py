"""Audio I/O and preparation helpers."""
from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

from . import SR


def load(path: str, sr: int = SR) -> np.ndarray:
    """Load any WAV/AIFF/FLAC as mono float32 at `sr`."""
    x, file_sr = sf.read(path, always_2d=True, dtype="float32")
    x = x.mean(axis=1)
    if file_sr != sr:
        g = gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g).astype(np.float32)
    return x


def save(path: str, x: np.ndarray, sr: int = SR, subtype: str = "PCM_24") -> None:
    sf.write(path, np.asarray(x, dtype=np.float32), sr, subtype=subtype)


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12))


def normalize_rms(x: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    return x * 10 ** ((target_db - rms_db(x)) / 20)


def peak_normalize(x: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    p = np.max(np.abs(x)) + 1e-12
    return x * (10 ** (peak_db / 20) / p)


def active_mask(x: np.ndarray, sr: int = SR, frame: int = 2048, hop: int = 512,
                rel_db: float = -35.0) -> np.ndarray:
    """Per-frame mask of where the guitar is actually playing (adaptive threshold)."""
    n = 1 + max(0, (len(x) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    e = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    ref = np.percentile(e, 95)
    return e > ref + rel_db


def active_audio(x: np.ndarray, sr: int = SR, **kw) -> np.ndarray:
    """Concatenate only the frames where the guitar is playing (drops silences/bleed gaps)."""
    hop = kw.get("hop", 512)
    frame = kw.get("frame", 2048)
    m = active_mask(x, sr, **kw)
    keep = np.zeros(len(x), bool)
    for i in np.flatnonzero(m):
        keep[i * hop: i * hop + frame] = True
    return x[keep]


def excerpt(x: np.ndarray, seconds: float, sr: int = SR) -> np.ndarray:
    """Pick the loudest-on-average window of `seconds` (good for fast optimisation)."""
    n = int(seconds * sr)
    if len(x) <= n:
        return x
    hop = sr // 4
    starts = np.arange(0, len(x) - n, hop)
    c = np.concatenate([[0], np.cumsum(x.astype(np.float64) ** 2)])
    energy = c[starts + n] - c[starts]
    s = int(starts[np.argmax(energy)])
    return x[s:s + n]

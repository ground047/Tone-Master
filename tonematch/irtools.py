"""Turn a matching EQ curve into a GP-180-ready cab IR (48 kHz, 2048 or 1024 samples)."""
from __future__ import annotations

import numpy as np

from . import SR
from .audio import load, save

N_FFT = 16384


def curve_to_minphase(bands: np.ndarray, gain_db: np.ndarray, n_taps: int = 2048,
                      sr: int = SR, max_boost_db: float = 15.0, max_cut_db: float = 36.0) -> np.ndarray:
    """Minimum-phase FIR whose magnitude follows `gain_db` at `bands` (Hz).
    Minimum phase keeps all energy at the start of the IR, so nothing is lost
    when the IR is cut to the pedal's 2048-sample limit."""
    f = np.fft.rfftfreq(N_FFT, 1 / sr)
    g = np.interp(np.log(np.maximum(f, 1)), np.log(bands), np.clip(gain_db, -max_cut_db, max_boost_db))
    mag = 10 ** (g / 20)
    # real cepstrum -> fold to minimum phase
    logmag = np.log(np.maximum(mag, 1e-6))
    cep = np.fft.irfft(logmag, N_FFT)
    fold = np.zeros(N_FFT)
    fold[0] = cep[0]
    fold[1:N_FFT // 2] = 2 * cep[1:N_FFT // 2]
    fold[N_FFT // 2] = cep[N_FFT // 2]
    h = np.fft.irfft(np.exp(np.fft.rfft(fold, N_FFT)), N_FFT)
    return fade_truncate(h, n_taps)


def fade_truncate(h: np.ndarray, n_taps: int) -> np.ndarray:
    h = h[:n_taps].copy()
    fl = n_taps // 8
    h[-fl:] *= np.hanning(2 * fl)[fl:]
    return h


def combine(cab_ir: np.ndarray | None, correction: np.ndarray, n_taps: int = 2048) -> np.ndarray:
    h = correction if cab_ir is None else np.convolve(cab_ir, correction)
    h = fade_truncate(h, n_taps)
    return h / (np.max(np.abs(h)) + 1e-12) * 0.9


def load_ir(path: str) -> np.ndarray:
    return load(path)


def save_ir(path: str, h: np.ndarray) -> None:
    save(path, h, SR, "PCM_24")


def apply_ir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve
    return fftconvolve(x, h)[: len(x)].astype(np.float32)

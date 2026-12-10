import json, sys, types
import numpy as np

from tonematch import SR
from tonematch.features import describe, ltas_db
from tonematch.irtools import curve_to_minphase
from tonematch.selftest import performance


def test_minphase_ir_follows_curve():
    bands = np.array([50, 500, 1000, 4000, 16000.0])
    db = np.array([0, 0, 6, 0, 0.0])
    h = curve_to_minphase(bands, db, n_taps=2048)
    assert len(h) == 2048
    H = 20 * np.log10(np.abs(np.fft.rfft(h, 48000)) + 1e-12)
    assert H[1000] - H[300] > 4  # boost is there
    # energy is front-loaded (min phase) so truncation to 2048 is safe
    assert np.sum(h[:512] ** 2) / np.sum(h**2) > 0.95


def test_descriptor_is_level_independent():
    x = performance(seed=3, seconds=8)
    a, b = describe(x), describe(x * 0.1)
    assert np.allclose(a.ltas, b.ltas, atol=1e-6)


def test_nam_file_roundtrip(tmp_path):
    sys.modules.setdefault("tkinter", types.ModuleType("tkinter"))
    from nam.models.recurrent import LSTM
    from tonematch.amps import NamAmp
    m = LSTM(hidden_size=4, sample_rate=SR)
    m.export(tmp_path, basename="tiny")
    amp = NamAmp(tmp_path / "tiny.nam")
    y = amp(np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1)
    assert y.shape == (SR,) and np.isfinite(y).all()

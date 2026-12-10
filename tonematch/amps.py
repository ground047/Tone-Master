"""Amp backends: real NAM captures, plus a tiny built-in amp used for tests."""
from __future__ import annotations

import json
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import SR


class Amp:
    name: str = "amp"

    def __call__(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class NamAmp(Amp):
    """Runs a .nam capture with the official neural-amp-modeler package (CPU is fine)."""

    def __init__(self, path: str | Path):
        # nam imports tkinter for its GUI trainer; we don't need it.
        sys.modules.setdefault("tkinter", types.ModuleType("tkinter"))
        import torch
        from nam.models import init_from_nam

        self.path = Path(path)
        self.name = self.path.stem
        with open(self.path) as fp:
            cfg = json.load(fp)
        self.meta = cfg.get("metadata", {}) or {}
        self.model = init_from_nam(cfg).eval()
        self.sample_rate = cfg.get("sample_rate", SR) or SR
        self._torch = torch

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            y = self.model(self._torch.from_numpy(np.ascontiguousarray(x, np.float32)), pad_start=True)
        return y.numpy().astype(np.float32)


class TestAmp(Amp):
    """Deterministic toy amp (tone stack + tanh clipping + output filter).
    Only used by the self-test so we have a known 'right answer'."""

    def __init__(self, name: str, pre_boost_hz: float, drive: float, dark: float):
        from pedalboard import Pedalboard, PeakFilter, LowpassFilter, HighpassFilter
        self.name = name
        self.drive = drive
        self.pre = Pedalboard([HighpassFilter(90), PeakFilter(pre_boost_hz, 8, 0.8)])
        self.post = Pedalboard([LowpassFilter(dark)])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = self.pre(x[None, :], SR)[0]
        y = np.tanh(self.drive * y) / np.tanh(self.drive)
        y = np.tanh(2.5 * y)  # second stage
        return self.post(y[None, :].astype(np.float32), SR)[0]


def test_amps() -> list[Amp]:
    return [
        TestAmp("clean_fender_ish", 1500, 1.5, 9000),
        TestAmp("crunch_plexi_ish", 900, 6.0, 7000),
        TestAmp("highgain_recto_ish", 700, 30.0, 6000),
    ]


def load_amps(paths: list[str]) -> list[Amp]:
    out: list[Amp] = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("**/*.nam")) if p.is_dir() else [p]
        out += [NamAmp(f) for f in files]
    return out

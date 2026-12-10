"""Pre-amp shaping and time effects, rendered with Spotify's pedalboard.
These are stand-ins for GP-180 blocks; the numbers are starting points to dial in."""
from __future__ import annotations

import numpy as np
from pedalboard import Pedalboard, HighpassFilter, PeakFilter, Delay, Reverb, Compressor

from . import SR

# name: (low, high) - optimiser works on 0..1 and maps to these ranges
PRE_SPACE = {
    "input_gain_db": (-18.0, 18.0),
    "pre_hpf_hz": (40.0, 400.0),        # 'tight' / TS-style bass cut before the amp
    "pre_mid_hz": (400.0, 2500.0),
    "pre_mid_db": (-6.0, 12.0),         # mid push like an overdrive into the amp
}
TIME_SPACE = {
    "delay_ms": (60.0, 900.0),
    "delay_feedback": (0.0, 0.7),
    "delay_mix": (0.0, 0.5),
    "reverb_size": (0.05, 0.95),
    "reverb_mix": (0.0, 0.5),
}


def unscale(space: dict, u: np.ndarray) -> dict:
    u = np.clip(u, 0, 1)
    return {k: lo + (hi - lo) * float(v) for (k, (lo, hi)), v in zip(space.items(), u)}


def scale(space: dict, params: dict) -> np.ndarray:
    return np.array([(params[k] - lo) / (hi - lo) for k, (lo, hi) in space.items()])


def pre_chain(x: np.ndarray, p: dict) -> np.ndarray:
    board = Pedalboard([
        HighpassFilter(p["pre_hpf_hz"]),
        PeakFilter(p["pre_mid_hz"], p["pre_mid_db"], 0.9),
    ])
    y = board(x[None, :].astype(np.float32), SR)[0]
    return y * 10 ** (p["input_gain_db"] / 20)


def time_fx(x: np.ndarray, p: dict) -> np.ndarray:
    board = Pedalboard()
    if p["delay_mix"] > 0.01:
        board.append(Delay(delay_seconds=p["delay_ms"] / 1000, feedback=p["delay_feedback"],
                           mix=p["delay_mix"]))
    if p["reverb_mix"] > 0.01:
        board.append(Reverb(room_size=p["reverb_size"], wet_level=p["reverb_mix"],
                            dry_level=1.0 - 0.5 * p["reverb_mix"], width=0.0))
    tail = np.zeros(int(1.5 * SR), np.float32)
    y = board(np.concatenate([x, tail])[None, :], SR)[0]
    return y[: len(x)]

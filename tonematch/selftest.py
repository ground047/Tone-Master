"""Synthetic end-to-end check where we KNOW the right answer.

Two different 'performances' are synthesised (different notes and rhythm, like
you playing along vs the record). The reference goes through a hidden chain;
the matcher only sees your DI and the reference and has to find that chain.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from . import SR
from .amps import test_amps
from .audio import normalize_rms, save
from .features import describe, loss_terms, total
from .fx import pre_chain, time_fx
from .irtools import apply_ir, curve_to_minphase, save_ir
from .match import Matcher, DEFAULT_PRE, NO_TIME

HIDDEN = dict(amp="crunch_plexi_ish",
              pre={"input_gain_db": 6.0, "pre_hpf_hz": 120.0, "pre_mid_hz": 1000.0, "pre_mid_db": 4.0},
              time={"delay_ms": 350.0, "delay_feedback": 0.3, "delay_mix": 0.25, "reverb_size": 0.4, "reverb_mix": 0.12})


def pluck(f0: float, dur: float, rng, sr=SR, bright=0.6) -> np.ndarray:
    n = int(sr / f0)
    excite = rng.standard_normal(n) * np.hanning(n) ** (1 - bright)
    x = np.zeros(int(dur * sr)); x[:n] = excite
    g = 0.996
    a = np.zeros(n + 2); a[0] = 1; a[n] = -g / 2; a[n + 1] = -g / 2
    return lfilter([1.0], a, x)


def performance(seed: int, seconds: float = 30.0, player: int = 0) -> np.ndarray:
    """A riff-ish DI: single notes and power chords in E minor pentatonic.
    Same `seed` = same part; different `player` = a different take of it
    (timing drift, different pick attack and dynamics), like you playing along."""
    rng = np.random.default_rng(seed)
    human = np.random.default_rng(1000 + player)
    scale = [82.4, 98.0, 110.0, 123.5, 146.8, 164.8, 196.0, 220.0, 246.9, 293.7, 329.6, 392.0]
    out = np.zeros(int((seconds + 2) * SR))
    t = 0.0
    while t < seconds:
        dur = rng.choice([0.125, 0.25, 0.25, 0.5, 0.75])
        root = rng.choice(scale)
        notes = [root, root * 1.5] if rng.random() < 0.35 else [root]
        vel = np.clip(rng.uniform(0.4, 1.0) * human.uniform(0.75, 1.25), 0.2, 1.2)
        jitter = human.normal(0, 0.012) if player else 0.0
        for f in notes:
            s = pluck(f, dur + 0.3, human if player else rng) * vel
            i = max(0, int((t + jitter) * SR)); out[i:i + len(s)] += s[: len(out) - i]
        if rng.random() < 0.12:
            t += rng.uniform(0.3, 0.8)  # gaps let the reverb/delay show
        t += dur
    return (0.25 * out / np.max(np.abs(out))).astype(np.float32)


def hidden_cab() -> np.ndarray:
    bands = np.array([50, 80, 120, 200, 400, 800, 1600, 3000, 5000, 8000, 16000.0])
    db = np.array([-14, -4, 3, 0, -4, 0, 2, 3, -3, -20, -40.0])
    return curve_to_minphase(bands, db)


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    amps = {a.name: a for a in test_amps()}
    di = performance(seed=1, player=1)         # you, playing the part
    record_di = performance(seed=1, player=0)  # the original take of the same part
    y = amps[HIDDEN["amp"]](pre_chain(record_di, HIDDEN["pre"]))
    ref = time_fx(normalize_rms(apply_ir(y, hidden_cab())), HIDDEN["time"])
    save(out / "your_di.wav", di); save(out / "reference_stem.wav", normalize_rms(ref, -18))

    # what the old way gets you: right amp, default settings, no EQ, no FX
    rd = describe(normalize_rms(ref))
    naive = time_fx(normalize_rms(amps[HIDDEN["amp"]](pre_chain(di, DEFAULT_PRE))), NO_TIME)
    naive_score = total(loss_terms(describe(normalize_rms(naive)), rd))

    m = Matcher(di, ref, list(amps.values()), None, search_seconds=20)
    best = m.run(top_k=2, rounds=2)
    ir = m.final_ir(best)
    save_ir(out / "matched_ir.wav", ir)
    full = m.render_full(best, ir)
    save(out / "preview.wav", normalize_rms(full, -18))
    final_score = total(loss_terms(describe(normalize_rms(full)), rd))
    ltas_err = float(np.mean(np.abs(describe(normalize_rms(full)).ltas - rd.ltas)))

    res = dict(found_amp=best.amp.name, hidden_amp=HIDDEN["amp"],
               found_pre={k: round(v, 1) for k, v in best.pre.items()}, hidden_pre=HIDDEN["pre"],
               found_time={k: round(v, 2) for k, v in best.time.items()}, hidden_time=HIDDEN["time"],
               naive_score=round(naive_score, 3), final_score=round(final_score, 3),
               spectrum_error_db=round(ltas_err, 2))
    for k, v in res.items():
        print(f"{k:18s} {v}")
    return res

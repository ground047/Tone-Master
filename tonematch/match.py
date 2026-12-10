"""The search: find amp + drive + EQ + time effects that make YOUR DI sound like the reference stem."""
from __future__ import annotations

from dataclasses import dataclass, field

import cma
import numpy as np

from . import SR
from .amps import Amp
from .audio import active_audio, excerpt, normalize_rms
from .features import Descriptor, describe, loss_terms, smooth_bands, total
from .fx import PRE_SPACE, TIME_SPACE, pre_chain, scale, time_fx, unscale
from .irtools import apply_ir, combine, curve_to_minphase

DEFAULT_PRE = {"input_gain_db": 0.0, "pre_hpf_hz": 60.0, "pre_mid_hz": 800.0, "pre_mid_db": 0.0}
NO_TIME = {"delay_ms": 300.0, "delay_feedback": 0.0, "delay_mix": 0.0, "reverb_size": 0.3, "reverb_mix": 0.0}


@dataclass
class Candidate:
    amp: Amp
    pre: dict
    time: dict
    correction_db: np.ndarray | None = None
    terms: dict = field(default_factory=dict)
    score: float = np.inf


class Matcher:
    def __init__(self, di: np.ndarray, ref: np.ndarray, amps: list[Amp], cab_ir: np.ndarray | None = None,
                 search_seconds: float = 8.0, log=print):
        self.di_full = di
        self.di = excerpt(active_audio(di), search_seconds)
        ref_active = active_audio(ref)
        self.ref_desc: Descriptor = describe(normalize_rms(ref_active[: 90 * SR]))
        self.amps = amps
        self.cab_ir = cab_ir
        self.log = log
        self._amp_cache: dict = {}

    # --- rendering ---------------------------------------------------------
    def _amp_out(self, amp: Amp, pre: dict) -> np.ndarray:
        key = (amp.name, tuple(round(v, 3) for v in pre.values()))
        if key not in self._amp_cache:
            y = amp(pre_chain(self.di, pre))
            if self.cab_ir is not None:
                y = apply_ir(y, self.cab_ir)
            if len(self._amp_cache) > 400:
                self._amp_cache.clear()
            self._amp_cache[key] = normalize_rms(y)
        return self._amp_cache[key]

    def _eq_match(self, y: np.ndarray, time: dict) -> tuple[np.ndarray, np.ndarray]:
        """Best smooth EQ (dB per band) so the chain's long-term spectrum matches the reference."""
        d = describe(time_fx(y, time))
        corr = smooth_bands(self.ref_desc.ltas - d.ltas, 2)
        h = curve_to_minphase(d.bands, corr)
        return corr, normalize_rms(apply_ir(y, h))

    def evaluate(self, amp: Amp, pre: dict, time: dict) -> Candidate:
        y = self._amp_out(amp, pre)
        corr, y_eq = self._eq_match(y, time)
        d = describe(time_fx(y_eq, time))
        terms = loss_terms(d, self.ref_desc)
        return Candidate(amp, dict(pre), dict(time), corr, terms, total(terms))

    # --- search stages -----------------------------------------------------
    def coarse_amp_scan(self, time: dict, gains=(-12, -6, -3, 0, 3, 6, 12)) -> list[Candidate]:
        out = []
        for amp in self.amps:
            best = min((self.evaluate(amp, {**DEFAULT_PRE, "input_gain_db": g}, time) for g in gains),
                       key=lambda c: c.score)
            self.log(f"  {amp.name:40s} best gain {best.pre['input_gain_db']:+5.1f} dB  score {best.score:.3f}")
            out.append(best)
        return sorted(out, key=lambda c: c.score)

    def refine_pre(self, cand: Candidate, evals: int = 80) -> Candidate:
        es = cma.CMAEvolutionStrategy(scale(PRE_SPACE, cand.pre), 0.15,
                                      {"bounds": [0, 1], "maxfevals": evals, "verbose": -9, "seed": 1})
        best = cand
        while not es.stop():
            xs = es.ask()
            cs = [self.evaluate(cand.amp, unscale(PRE_SPACE, x), cand.time) for x in xs]
            es.tell(xs, [c.score for c in cs])
            best = min([best, *cs], key=lambda c: c.score)
        return best

    def refine_time(self, cand: Candidate, evals: int = 120) -> Candidate:
        y = self._amp_out(cand.amp, cand.pre)
        h = curve_to_minphase(self.ref_desc.bands, cand.correction_db)
        y_eq = normalize_rms(apply_ir(y, h))

        def f(time):
            d = describe(time_fx(y_eq, time))
            t = loss_terms(d, self.ref_desc)
            return t, total(t)

        x0 = scale(TIME_SPACE, {**cand.time, "delay_mix": max(cand.time["delay_mix"], 0.1),
                                "reverb_mix": max(cand.time["reverb_mix"], 0.1)})
        es = cma.CMAEvolutionStrategy(x0, 0.25, {"bounds": [0, 1], "maxfevals": evals, "verbose": -9, "seed": 2})
        best_t, (best_terms, best_s) = cand.time, (cand.terms, cand.score)
        # also try a delay-time grid seed so CMA doesn't miss the right repeat
        while not es.stop():
            xs = es.ask()
            res = [f(unscale(TIME_SPACE, x)) for x in xs]
            es.tell(xs, [r[1] for r in res])
            for x, (t, s) in zip(xs, res):
                if s < best_s:
                    best_t, best_terms, best_s = unscale(TIME_SPACE, x), t, s
        return self.evaluate(cand.amp, cand.pre, best_t)

    def run(self, top_k: int = 2, rounds: int = 2) -> Candidate:
        self.log("Stage 1: scanning amps and gain")
        cands = self.coarse_amp_scan(NO_TIME)[:top_k]
        best = None
        for c in cands:
            self.log(f"Stage 2: refining {c.amp.name}")
            for r in range(rounds):
                c = self.refine_pre(c)
                self.log(f"  round {r+1} drive/pre-EQ -> score {c.score:.3f}")
                c = self.refine_time(c)
                self.log(f"  round {r+1} delay/reverb -> score {c.score:.3f}")
            if best is None or c.score < best.score:
                best = c
        return best

    # --- outputs -------------------------------------------------------------
    def final_ir(self, cand: Candidate, n_taps: int = 2048) -> np.ndarray:
        corr = curve_to_minphase(self.ref_desc.bands, cand.correction_db, n_taps=4096)
        return combine(self.cab_ir, corr, n_taps)

    def render_full(self, cand: Candidate, ir: np.ndarray) -> np.ndarray:
        y = cand.amp(pre_chain(self.di_full, cand.pre))
        y = apply_ir(y, ir)
        return time_fx(normalize_rms(y), cand.time)


def refine_ir(ref: np.ndarray, played: np.ndarray, current_ir: np.ndarray, amount: float = 0.7,
              n_taps: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hardware loop: you play the patch on the GP-180, record it, and this nudges the IR
    so the pedal's real output moves toward the reference. Returns (new_ir, bands, diff_db)."""
    r = describe(normalize_rms(active_audio(ref)[: 90 * SR]))
    p = describe(normalize_rms(active_audio(played)))
    diff = r.ltas - p.ltas
    corr = amount * smooth_bands(diff, 2)
    h = curve_to_minphase(r.bands, corr, n_taps=4096)
    return combine(current_ir, h, n_taps), r.bands, diff

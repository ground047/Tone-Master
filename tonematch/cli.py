"""Command line: tonematch separate | match | compare | refine | selftest"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import SR
from .audio import active_audio, load, normalize_rms, save


def cmd_separate(a):
    from .separate import separate
    print(separate(a.song, a.out))


def cmd_match(a):
    from .amps import load_amps
    from .irtools import load_ir, save_ir
    from .match import Matcher
    from .report import write

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    di, ref = load(a.di), load(a.ref)
    amps = load_amps(a.amps)
    if not amps:
        raise SystemExit("No .nam files found in --amps")
    cab = load_ir(a.cab) if a.cab else None
    print(f"{len(amps)} amp capture(s); DI {len(di)/SR:.1f}s; reference {len(ref)/SR:.1f}s")
    m = Matcher(di, ref, amps, cab, search_seconds=a.seconds)
    best = m.run(top_k=a.top, rounds=a.rounds)
    ir = m.final_ir(best, a.ir_len)
    save_ir(out / "matched_ir.wav", ir)
    save(out / "preview.wav", normalize_rms(m.render_full(best, ir), -18))
    print(write(out, best, "matched_ir.wav", "preview.wav").read_text())


def cmd_compare(a):
    from .features import describe, loss_terms, total
    r = describe(normalize_rms(active_audio(load(a.ref))[: 90 * SR]))
    p = describe(normalize_rms(active_audio(load(a.take))))
    t = loss_terms(p, r)
    print(f"score {total(t):.3f}  " + "  ".join(f"{k}={v:.3f}" for k, v in t.items()))
    diff = r.ltas - p.ltas
    print("\nWhere your take differs (positive = reference has MORE here):")
    for f0, f1, label in [(60, 150, "lows"), (150, 400, "low-mids"), (400, 1200, "mids"),
                          (1200, 3000, "upper-mids"), (3000, 6000, "presence"), (6000, 12000, "fizz/air")]:
        m = (r.bands >= f0) & (r.bands < f1)
        print(f"  {label:11s} {f0:>5}-{f1:<5} Hz  {diff[m].mean():+5.1f} dB")
    df = p.flatness - r.flatness
    print(f"\nDistortion: {'MORE gain than reference' if df > 0.01 else 'LESS gain than reference' if df < -0.01 else 'about right'} ({df:+.3f})")
    dg = p.gap_floor - r.gap_floor
    print(f"Ambience between notes: {'more' if dg > 2 else 'less' if dg < -2 else 'about the same'} than reference ({dg:+.1f} dB)")


def cmd_refine(a):
    from .irtools import load_ir, save_ir
    from .match import refine_ir
    ir, bands, diff = refine_ir(load(a.ref), load(a.take), load_ir(a.ir), amount=a.amount, n_taps=a.ir_len)
    save_ir(a.out, ir)
    print(f"Wrote {a.out}. Average remaining difference was {np.mean(np.abs(diff)):.2f} dB per band.")


def cmd_selftest(a):
    from .selftest import run
    run(Path(a.out))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tonematch")
    sub = ap.add_subparsers(required=True)

    s = sub.add_parser("separate", help="isolate the guitar stem from a song (Demucs)")
    s.add_argument("song"); s.add_argument("--out", default="stems"); s.set_defaults(f=cmd_separate)

    s = sub.add_parser("match", help="search for the chain that makes your DI sound like the stem")
    s.add_argument("--di", required=True, help="your dry DI of the same part (WAV)")
    s.add_argument("--ref", required=True, help="isolated guitar stem of the reference (WAV)")
    s.add_argument("--amps", nargs="+", required=True, help=".nam files or folders of them")
    s.add_argument("--cab", help="optional cab IR if your captures are amp-only")
    s.add_argument("--out", default="out")
    s.add_argument("--seconds", type=float, default=8.0, help="DI excerpt length used while searching")
    s.add_argument("--top", type=int, default=2, help="how many amps to refine in depth")
    s.add_argument("--rounds", type=int, default=2)
    s.add_argument("--ir-len", type=int, default=2048, choices=[1024, 2048])
    s.set_defaults(f=cmd_match)

    s = sub.add_parser("compare", help="score a GP-180 recording against the reference")
    s.add_argument("--ref", required=True); s.add_argument("--take", required=True); s.set_defaults(f=cmd_compare)

    s = sub.add_parser("refine", help="nudge the IR using a real GP-180 recording")
    s.add_argument("--ref", required=True); s.add_argument("--take", required=True)
    s.add_argument("--ir", required=True); s.add_argument("--out", required=True)
    s.add_argument("--amount", type=float, default=0.7)
    s.add_argument("--ir-len", type=int, default=2048, choices=[1024, 2048])
    s.set_defaults(f=cmd_refine)

    s = sub.add_parser("selftest", help="synthetic test where the right answer is known")
    s.add_argument("--out", default="selftest_out"); s.set_defaults(f=cmd_selftest)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()

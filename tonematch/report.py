"""Human-readable output: what to load and dial in on the GP-180."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import band_centers


def _eq_summary(bands, corr_db, n=6):
    """Largest EQ moves, as a hint of what the IR is doing (it's already baked in)."""
    idx = np.argsort(-np.abs(corr_db))
    picked = []
    for i in idx:
        if all(abs(np.log2(bands[i] / bands[j])) > 0.66 for j in picked):
            picked.append(i)
        if len(picked) == n:
            break
    return [(float(bands[i]), float(corr_db[i])) for i in sorted(picked)]


def write(outdir: Path, cand, ir_name: str, preview_name: str, extra: dict | None = None) -> Path:
    bands = band_centers()
    eq = _eq_summary(bands, cand.correction_db)
    data = {
        "amp_capture": cand.amp.name,
        "pre_amp": {k: round(v, 2) for k, v in cand.pre.items()},
        "time_effects": {k: round(v, 3) for k, v in cand.time.items()},
        "ir_file": ir_name,
        "eq_baked_into_ir": [{"hz": round(f), "db": round(g, 1)} for f, g in eq],
        "match_terms": {k: round(v, 4) for k, v in cand.terms.items()},
        "score": round(cand.score, 4),
        **(extra or {}),
    }
    (outdir / "result.json").write_text(json.dumps(data, indent=2))
    p, t = cand.pre, cand.time
    lines = [
        "# Tone match result",
        "",
        f"Match score: **{cand.score:.3f}** (lower is better; compare runs on the same song, not across songs)",
        "",
        "## Load on the GP-180",
        f"1. **NAM / SnapTone block:** `{cand.amp.name}`",
        f"2. **Cab / IR block:** `{ir_name}` (custom IR with the matching EQ already built in). Turn off any other cab.",
        "",
        "## Dial in (starting points, then trust your ears and the `compare` step)",
        f"- **Level into the amp:** {p['input_gain_db']:+.1f} dB relative to your DI. Raise the NAM block's input/gain"
        " (or put a clean boost before it) by about this much.",
        f"- **EQ before the amp:** low cut ~{p['pre_hpf_hz']:.0f} Hz; {p['pre_mid_db']:+.1f} dB around {p['pre_mid_hz']:.0f} Hz"
        + ("  (a mid push like this is what an overdrive pedal in front of the amp does)" if p["pre_mid_db"] > 3 else ""),
    ]
    if t["delay_mix"] > 0.03:
        lines.append(f"- **Delay:** {t['delay_ms']:.0f} ms, feedback ~{100*t['delay_feedback']:.0f}%, mix ~{100*t['delay_mix']:.0f}%")
    else:
        lines.append("- **Delay:** none detected")
    if t["reverb_mix"] > 0.03:
        lines.append(f"- **Reverb:** size ~{100*t['reverb_size']:.0f}%, mix ~{100*t['reverb_mix']:.0f}%"
                     " (room/plate; this is a generic reverb, so match by ear)")
    else:
        lines.append("- **Reverb:** none or very little detected")
    lines += ["", "## What the IR's EQ is doing", ""]
    lines += [f"- {f:,.0f} Hz: {g:+.1f} dB" for f, g in eq]
    lines += ["", f"Preview of your DI through this chain: `{preview_name}`", ""]
    path = outdir / "RESULT.md"
    path.write_text("\n".join(lines))
    return path

# Tone Master (`tonematch`)

Match the guitar tone on a record using **your own dry guitar**, then load the
result on a **Valeton GP-180**.

Instead of "find a NAM of the amp they used and guess the rest", it searches:
it runs your DI through candidate NAM captures, drive, EQ, delay and reverb,
measures how far the result is from the isolated guitar on the record, and
keeps adjusting until the gap stops shrinking. The EQ difference that's left
is built into a **custom cab IR**, so the pedal reproduces it exactly.

## Why not just train a NAM on my DI and the record?
NAM learns from the *same performance* recorded dry and wet, lined up to the
sample. Your take and the record are different performances, so we compare
things that describe the tone whatever notes are played: long-term
frequency balance, distortion amount, dynamics, how much sound fills the gaps
between notes, and delay repeats.

## Install (Apple Silicon Mac)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[separate,dev]"
tonematch selftest            # ~3 min synthetic check, see "Self-test" below
```

## Workflow
1. **Get the guitar stem**
   `tonematch separate song.wav` → `stems/htdemucs_6s/song/guitar.wav`.
   Trim it in Logic to a section where the tone you want plays (20–60 s is plenty).
2. **Record your DI** of the *same part* (see "Recording a dry DI through the GP-180").
3. **Collect candidate amps**: a folder of `.nam` files (e.g. from TONE3000) for the
   amp you think was used and a few neighbours. Full-rig captures (amp + cab) work best;
   for amp-only captures pass a cab IR with `--cab`.
4. **Match**
   ```bash
   tonematch match --di my_di.wav --ref guitar.wav --amps ./nams --out out/
   ```
   You get `out/RESULT.md` (what to load and dial in), `out/matched_ir.wav`
   (2048-sample 48 kHz IR for the GP-180), `out/preview.wav`, `out/result.json`.
5. **Load on the GP-180**: import the chosen `.nam` through Valeton's editor (SnapTone),
   load `matched_ir.wav` into an IR slot, set the drive/EQ/delay/reverb from RESULT.md.
6. **Close the loop with the real pedal**: record yourself playing the part through
   the new patch, then
   ```bash
   tonematch compare --ref guitar.wav --take gp180_take.wav    # what's still off, in plain words
   tonematch refine  --ref guitar.wav --take gp180_take.wav --ir out/matched_ir.wav --out out/ir_v2.wav
   ```
   Load `ir_v2.wav`, record again, repeat until `compare` stops improving.

## Recording a dry DI through the GP-180
* Logic: 48 kHz, 24-bit, mono track, input from the GP-180.
* If the GP-180 offers a separate dry/unprocessed USB channel, use it.
  (Not confirmed for the GP-180; check Logic's input list for extra channels.)
* Otherwise make a **blank patch**: every block off (no amp, cab, EQ, drive, gate,
  delay, reverb), patch and master volume at unity. That is a DI.
* Peaks around −12 to −6 dBFS, never clipping. Use the guitar and pickup you'll use live.
* Keep the input level the same between the DI and later takes; the amp "gain"
  result is measured relative to it.

## Self-test
`tonematch selftest` makes a fake riff, plays it through a hidden chain
(crunch amp, +6 dB drive, +4 dB mid push at 1 kHz, a cab, 350 ms delay, light reverb),
then gives the matcher a *different take* of the same riff. Latest run:

| | hidden | found |
|---|---|---|
| amp (of 3) | crunch | crunch ✔ |
| mid push | +4 dB @ 1000 Hz | +6.5 dB @ 1012 Hz |
| low cut | 120 Hz | 177 Hz |
| delay | 350 ms, 30% fb, 25% mix | 328 ms, 34% fb, 16% mix |
| drive | +6 dB | +0.6 dB ✘ |
| reverb mix | 12% | 48% ✘ |

Overall match score 7.1 → 2.6 vs "right amp, default settings", average spectrum
error 0.84 dB. Known weakness: **drive and reverb trade off** (both thicken the
sound between notes), so expect to correct those by ear or with `compare`.

## Limits
* Separation bleed, double-tracked or stacked guitars, and mastering compression
  all leak into the "reference".
* Delay/reverb are generic models; their numbers are starting points for GP-180 blocks.
* Can't write GP-180 preset files directly (format isn't public).
* Which NAM sizes the GP-180's SnapTone conversion accepts is still untested.

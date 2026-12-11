# Roadmap

Ideas for getting from "close" to "near exact". Not started unless marked.

## Fine-tune the NAM weights directly (later)
A .nam file is a neural network's weights, not knobs, so the numbers can't be
edited by hand meaningfully. They *can* be trained further: start from the best
capture, run the DI through it, score against the reference stem with the
performance-independent loss (made differentiable), and let gradient descent
nudge the weights. Guard against overfitting: small learning rate, few steps,
regularise toward the original weights, hold out part of the stem, and check
by ear that it still behaves like an amp on notes it wasn't tuned on.

## Play-along alignment
Record the DI while playing along to the song, then time-align it note by note
to the stem (dynamic time warping on pitch/onsets). With note-level pairs we
can compare the *same notes*, which removes most of the performance difference
and makes the loss much sharper.

## Pitch-matched comparison
Even without full alignment: find moments where the DI and the stem play the
same pitch/chord and compare only those frames.

## Bake the whole chain into one NAM
Re-amp the standard NAM training signal through the matched chain (drive,
amp, EQ, IR) and train one capture of the lot. The pedal then loads a single
file instead of approximated settings.

## Gradient-based chain search
Replace the CMA-ES search with differentiable effect models (e.g. NablAFx-style
gray-box blocks) so all settings are optimised together. This should fix the
drive vs reverb confusion.

## Perceptual score
Add a learned audio-similarity measure alongside the hand-made features, and a
blind A/B helper in the CLI for final checks by ear.

"""Pull the guitar out of a full mix with Demucs (htdemucs_6s has a dedicated guitar stem)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def separate(song: str, outdir: str = "stems", model: str = "htdemucs_6s") -> Path:
    """Runs Demucs and returns the path to guitar.wav. Needs `pip install demucs`."""
    subprocess.run([sys.executable, "-m", "demucs", "-n", model, "-o", outdir, song], check=True)
    stem = Path(outdir) / model / Path(song).stem / "guitar.wav"
    if not stem.exists():
        raise FileNotFoundError(stem)
    return stem

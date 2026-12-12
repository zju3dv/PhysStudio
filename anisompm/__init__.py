"""Directional fracture and split-surface reconstruction for three food scenes."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESETS = json.loads((HERE / "presets.json").read_text())
FPS = 24


def validate(scene, frames, width, gpu):
    if not gpu.isdecimal():
        raise ValueError("AnisoMPM requires a numeric GPU index")
    if width is not None and (width < 64 or width % 32):
        raise ValueError("Choose an output width of at least 64 pixels divisible by 32")
    last = PRESETS[scene]["frames"]
    if frames is not None and not 2 <= frames <= last:
        raise ValueError(f"Choose 2 to {last} frames for {scene}")

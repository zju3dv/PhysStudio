"""Optical ray tracing and differentially rotating disks."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESETS = json.loads((HERE / "presets.json").read_text())


def validate(scenes, frames, width, gpu):
    if not gpu.isdecimal():
        raise ValueError("Black Holes requires a numeric CUDA GPU index")
    if width is not None and (width < 64 or width % 32):
        raise ValueError("Use a width of at least 64 pixels divisible by 32")
    limit = min(PRESETS[k]["frames"] for k in scenes)
    if frames is not None and not 1 <= frames <= limit:
        raise ValueError(f"Choose 1 to {limit} frames for this selection")

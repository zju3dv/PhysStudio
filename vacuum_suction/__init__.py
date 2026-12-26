"""Scene settings and dependency-free command validation."""

import json
from pathlib import Path
import re

PRESETS = json.loads(Path(__file__).with_name("presets.json").read_text())


def validate_options(scene, frames, width, gpu):
    if scene not in PRESETS:
        raise ValueError("Choose one of " + ", ".join(PRESETS))
    limit = PRESETS[scene]["frames"]
    if frames is not None and (type(frames) is not int or not 1 <= frames <= limit):
        raise ValueError(f"{scene} supports 1 to {limit} frames")
    if width is not None and (type(width) is not int or width < 32 or width % 2):
        raise ValueError("Use an even image width of at least 32")
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", str(gpu)):
        raise ValueError("Use a single GPU index or UUID")

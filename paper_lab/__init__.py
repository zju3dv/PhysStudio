"""Presets and command validation without graphics dependencies."""

import json
import re
from pathlib import Path

PRESETS = json.loads(Path(__file__).with_name("presets.json").read_text())


def validate_options(scene, frames, width, gpu):
    if scene not in PRESETS:
        raise ValueError("Choose one of " + ", ".join(PRESETS))
    limit = PRESETS[scene]["frames"]
    if frames is not None and not 1 <= frames <= limit:
        raise ValueError(f"{scene} supports 1 to {limit} frames")
    if width is not None and (width < 32 or width % 2):
        raise ValueError("Use an even image width of at least 32")
    if not re.fullmatch(r"cpu|[0-9]+|GPU-[0-9a-fA-F-]+", str(gpu)):
        raise ValueError("Use a single GPU index, UUID or cpu")

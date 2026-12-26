"""NeDO scene options. Importing this module requires no simulation packages."""

import json
from pathlib import Path
import re

PRESETS = json.loads(
    Path(__file__).with_name("presets.json").read_text(encoding="utf-8")
)


def validate_options(scene, frames, width, gpu):
    if scene not in PRESETS:
        raise ValueError("Choose one of " + ", ".join(PRESETS))
    if frames is not None and not 1 <= frames <= PRESETS[scene]["frames"]:
        raise ValueError("Choose between 1 and 192 frames")
    if width is not None and (width < 32 or width % 2):
        raise ValueError("Use an even width of at least 32 pixels")
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", str(gpu)):
        raise ValueError("Use a single GPU index or UUID")

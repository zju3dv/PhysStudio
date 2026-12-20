"""Displacement-controlled crushing and fracture."""


import re


def validate_options(scene, frames, width, gpu):
    if scene not in {"can", "copper", "porcelain"}:
        raise ValueError("Choose can, copper or porcelain")
    if frames is not None and not 1 <= frames <= 180:
        raise ValueError("Hydraulic Press supports 1 to 180 frames")
    if width is not None and (width < 32 or width % 2):
        raise ValueError("Use an even image width of at least 32")
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", str(gpu)):
        raise ValueError("Use a single GPU index or UUID")

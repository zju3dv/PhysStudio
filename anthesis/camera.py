"""Timed camera framing in studio units."""
import numpy as np
from .model import smooth


def camera(A, i, k):
    frac = i / (len(A["time"]) - 1)
    u = smooth(frac)
    zoom = smooth((frac + 0.025) / 0.43)
    rise = smooth((frac - 0.24) / 0.70)
    az = np.deg2rad(-116 + 75 * u)
    height = np.deg2rad(8 + (dict(rose=27, lily=19, dahlia=42)[k]) * rise)
    eye = np.array([np.cos(height) * np.cos(az), np.cos(height) * np.sin(az), np.sin(height)])
    head = A["stem"][i, -1] * 0.01
    axis = A["rotation"][i, :, 2]
    # Progress from a portrait of the stem to a detailed view of the corolla.
    off = dict(lily=0.45, rose=0.202, dahlia=0.19)[k]
    target = head + axis * (off * A["size"][i] - 0.34 * (1.0 - zoom))
    target[2] -= dict(lily=0.255, rose=0.02, dahlia=0.165)[k] * rise
    width = 2.42 + (dict(lily=2.15, rose=1.57, dahlia=2.11)[k] - 2.42) * zoom
    width += dict(lily=1.24, rose=0.18, dahlia=1.16)[k] * smooth(
        (frac - (0.44 if k == "lily" else 0.27)) / (0.32 if k == "lily" else 0.48)
    )
    return target, eye, width

"""Water supply, growth fields and elastic strip equilibrium in the flower head."""
import numpy as np
from pathlib import Path
import json

DEFAULT_STEPS = 6144
PRESETS = json.loads(Path(__file__).with_name("presets.json").read_text())


def smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def plant(c):
    """Distribute nodes and whorls. The outermost whorl has depth zero."""
    rng = np.random.default_rng(c["seed"])
    kind = c["case"]
    data = []
    phase = 0.15
    for j, n in enumerate([c["sepals"]] + c["counts"]):
        if not n:
            continue
        phase += np.pi / n * (1.0 if kind == "lily" else 0.93) + (0.14 if kind == "rose" else 0.0)
        for k in range(n):
            d = (j - 1) / max(1, len(c["counts"]) - 1)
            a = phase + 2 * np.pi / n * (k + rng.uniform(-0.036, 0.036))
            offset = rng.uniform(-1, 1)
            if j == 0:
                r, z, L, w = 10, -3, 54, 10.0
                if kind == "dahlia":
                    r, z, L, w = 22.5, -4, 54, 9.1
                start = 0.04 + 0.026 * offset
                span = 0.44 + 0.04 * offset
            elif kind == "lily":
                r, z, L, w = 6.7 - 2.4 * d, 1.3 * d, c["length"] * (1 - 0.045 * d), 19 + 3.6 * d
                start = 0.18 + 0.105 * d + 0.034 * offset
                span = 0.672 + 0.042 * offset
            elif kind == "rose":
                r, z, L, w = (
                    8.8 - 7.95 * d,
                    d * 8.2,
                    c["length"] * (1 - 0.34 * d),
                    28 * (1 - 0.57 * d**1.45),
                )
                start = 0.163 + 0.38 * d + 0.032 * offset
                span = 0.54 - 0.067 * d + 0.02 * offset
            else:
                r, z, L, w = (
                    20.5 - 19.9 * d,
                    9.4 * (1 - (1 - d) ** 2),
                    c["length"] * (1 - 0.76 * d**1.25),
                    11.1 * (1 - 0.73 * d**1.7),
                )
                start = 0.15 + 0.52 * d + 0.023 * offset
                span = 0.425 - 0.113 * d + 0.02 * offset
            data.append(
                (
                    a,
                    r,
                    z,
                    L * (1 + 0.043 * offset),
                    w * rng.uniform(0.93, 1.06),
                    d,
                    j,
                    n,
                    start,
                    span,
                    offset,
                    rng.uniform(0, 6.283),
                )
            )
    return np.array(data, dtype=np.float64)


def fields(c, P, N):
    """Intrinsic rotation increments of the axial material frame, in radians."""
    a, r, z, L, w, d, j, n, on, dur, e, phi = P.T[:, :, None]
    s = (np.arange(N) + 0.5) / N
    calyx = j == 0
    d = d.clip(0, 1)
    k = c["case"]
    if k == "lily":
        bud = 22 - 38 * s - 25 * s**5 + e * 1.3
        rise = 30 + 54 * s + 36 * s**2 + (1 - d) * 6 + e * 4
        reflex = (33 + 12 * (1 - d) + e * 9) * s**3
    elif k == "rose":
        bud = (39 - 24 * d) * (1 - s) ** 2 - (43 - 23 * d) * s**3 + 2
        rise = (59 - 38 * d) + (32 - 39 * d) * s - (43 - 24 * d) * np.sin(np.pi * s) + e * 3
        reflex = (84 - 36 * d + e * 13) * s**6
    else:
        bud = (23 - 18 * d) * (1 - s) ** 3 - 42 * s**4 * (1 - 0.94 * d)
        rise = 114 - 94 * d + 6 * s - 14 * np.sin(np.pi * s) + e * 2
        reflex = (22 - 22 * d + e * 6) * s**4
    bud = np.where(calyx, 57 * (1 - s) ** 2 - 41 * s**3, bud)
    rise = np.where(calyx, 85 + 47 * s + e * 8, rise)
    reflex = np.where(calyx, 25 * s**3, reflex)

    def increments(deg):
        return np.diff(np.deg2rad(deg), axis=1, prepend=0.0)

    # The drive consists of a primary strain and a delayed apical strain.
    return increments(bud), increments(rise - bud), increments(reflex)


def stem(c, t):
    """Tropism, peduncle extension, and leaf expansion on the plant clock."""
    u = smooth(t / 0.58)
    s = np.linspace(0, 1, 41)
    h = c["stem"] * (0.61 + 0.39 * u)
    x = (-15 + 20 * u) * s + 11 * np.sin(s * 5.2) * s
    y = 7 * s**2 - 14 * s**4
    x += s**5 * 6 * u
    center = np.stack((x, y, h * s), -1)
    tilt = np.deg2rad(c["tilt"] * (0.30 + 0.7 * smooth((t - 0.12) / 0.79)))
    az = np.deg2rad(-68 + 9 * u)
    axis = np.array([np.cos(az) * np.sin(tilt), np.sin(az) * np.sin(tilt), np.cos(tilt)])
    right = np.cross([0.0, 1.0, 0.0], axis)
    right /= np.linalg.norm(right)
    rot = np.column_stack([right, np.cross(axis, right), axis])
    return center, rot


def neighbors(P):
    # Unilateral angular exclusion against the two neighboring whorls.
    ids = np.full((len(P), 2), -1, dtype=np.int32)
    for i, p in enumerate(P):
        for l, j in enumerate([p[6] - 1, p[6] + 1]):
            candidates = np.where(P[:, 6] == j)[0]
            if len(candidates):
                ids[i, l] = candidates[np.argmax(np.cos(p[0] - P[candidates, 0]))]
    return ids

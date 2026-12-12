"""Material coordinates on each growing strip, foliage and floral organs, in mm."""
import numpy as np
from functools import lru_cache
from .model import smooth

pi = np.pi
sin, cos = np.sin, np.cos


def unit(x):
    return x / np.maximum(1.0e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def polar(a):
    return xyz(cos(a), sin(a), 0.0)


def spline(y, n):
    # Cubic interpolation of a material line with one-sided end tangents
    d = np.concatenate((2 * y[:, :1] - y[:, 1:2], y, 2 * y[:, -1:] - y[:, -2:-1]), axis=1)
    s = np.linspace(0, y.shape[1] - 1, n)
    i = np.minimum(s.astype(int), y.shape[1] - 2)
    u = (s - i)[None, :, None]
    a, b, c, e = [d[:, i + k] for k in range(4)]
    return b + 0.5 * u * ((c - a) + u * (2 * a - 5 * b + 4 * c - e + u * (3 * b - 3 * c + e - a)))


@lru_cache(None)
def uvgrid(n, m):
    return np.linspace(0, 1, n)[None, :, None], np.linspace(-1, 1, m)[None, None, :]


def patch(points, s, v, hue=0.0, pigment=1.0):
    shape = points.shape[:-1]
    attrs = np.stack([np.broadcast_to(x, shape) for x in [s, v * 0.5 + 0.5, hue, pigment]], axis=-1)
    return points, attrs


def petals(P, rz, turn, growth, size, kind, is_sepal):
    # Positive angle points away from the floral axis. The adaxial normal points inward.
    a, r, z, L, w, d, j, count, on, dur, e, phi = P.T[:, :, None, None]
    d = d.clip(0, 1)
    n, m = (55, 31) if kind != "dahlia" else (33, 15)
    s, v = uvgrid(n, m)
    G = spline(growth[..., None], n).clip(0, 1)
    R, Z = np.split(spline(rz, n), 2, axis=-1)
    th = spline(turn[..., None], n)
    R = np.maximum(0.19, R)
    if is_sepal:
        width = w * (0.034 + 0.99 * sin(pi * s**0.74) ** 0.83) * (0.98 - 0.16 * G)
        wrap = 0.75 - 0.44 * G
        cup = 0.26 * G
        curl = 0.045 * sin(5 * pi * s + phi)
        skew = 0.08 * sin(phi)
        rim = 0.045
        arch = 0.006
    elif kind == "lily":
        width = w * (0.169 * (1 - s) ** 3 + 0.024 + sin(pi * s**1.09) ** 0.72) * (0.72 + 0.35 * G)
        wrap = 0.97 - 0.94 * G
        cup = 0.18 + 0.13 * sin(pi * s) - 0.2 * G * s
        curl = 0.08 * sin(4 * pi * s + phi) * G
        skew = (0.14 + 0.15 * sin(phi)) * s
        rim = 0.044
        arch = 0.012
    elif kind == "rose":
        width = w * (0.060 + sin(2.58 * s**1.42) ** 0.73) * (0.63 + 0.24 * G)
        width = width * (1 - 0.045 * s**8 * v**6)
        wrap = 0.94 - G * (0.69 - 0.31 * d)
        cup = 0.07 + 0.25 * G * (1 - s) + 0.1 * d
        curl = -0.218 * s * (0.78 + 0.22 * G) + 0.06 * sin(4 * pi * s + phi)
        skew = -0.69 * s**1.4 + 0.095 * sin(phi) * s
        rim = 0.024
        arch = 0.0
    else:
        width = w * (0.027 + sin(pi * s**1.06) ** 0.60) * (0.64 + 0.36 * G)
        wrap = 0.61 - 0.55 * G
        cup = 0.55 + 0.51 * d - 0.16 * G
        curl = 0.085 * sin(phi) * s + 0.07
        skew = -0.19 * s + 0.06 * sin(phi) * s
        rim = 0.017
        arch = 0.003
    width = width * size
    # A transverse arc changes from involute to open. A regularized angular
    # span keeps the closed margins wrapped around the floral axis.
    A = width / R
    if is_sepal:
        cap = 1.03
    elif kind == "rose":
        cap = 1.85
    elif kind == "lily":
        cap = 1.27
    else:
        cap = 0.86
    sweep = cap * np.tanh(A * wrap / cap)
    az = a + skew + sweep * v
    band = width * (1.0 - wrap)
    tangent = band * np.sinc(cup * v / np.pi) * v
    edge = width * (cup * (1.0 - 0.72 * wrap) * v * v + curl * v)
    # Ripples from excess edge length with an optional apical notch.
    edge += (
        width
        * (v**4)
        * rim
        * (sin(23 * s + phi + 3 * v) + 0.44 * sin(47 * s + phi + 6 * v))
        * (0.3 + 0.7 * G)
    )
    edge += width * (0.036 * np.exp(-80 * v * v) + 0.017 * sin(4 * pi * v + phi) * s)
    tip = (
        L
        * size
        * arch
        * s**4
        * (0.65 * sin(4.9 * v + phi) - 0.5 * cos(7 * v + e) - 0.4 * sin(phi))
    )
    if kind == "rose" and not is_sepal:
        tip += (
            L
            * size
            * s**3
            * (0.017 * sin(v * 6 + phi) - 0.065 * v**2 - 0.029 * cos(5 * v + phi * 0.52))
        )
        edge -= width * (0.044 + 0.055 * G) * s**3 * (1 + sin(5 * v + phi))
    rad = R - edge * cos(th) + tip * sin(th)
    h = Z + edge * sin(th) + tip * cos(th)
    points = xyz(rad * cos(az) - tangent * sin(az), rad * sin(az) + tangent * cos(az), h)
    if kind == "rose" and not is_sepal:
        # Round the two apical corners of the strip in material space.
        for _ in range(5):
            for sign in (1, -1):
                border = np.concatenate(
                    [points[:, -9:-1, 0 if sign == 1 else -1], points[:, -1, ::sign][:, :9]], axis=1
                )
                border[:, 1:-1] = (
                    0.25 * border[:, :-2] + 0.5 * border[:, 1:-1] + 0.25 * border[:, 2:]
                )
                points[:, -9:-1, 0 if sign == 1 else -1] = border[:, :8]
                points[:, -1, ::sign][:, :9] = border[:, 8:]
            points[:, -8:-1, 1:-1] = 0.25 * (
                points[:, -9:-2, 1:-1]
                + points[:, -7:, 1:-1]
                + points[:, -8:-1, :-2]
                + points[:, -8:-1, 2:]
            )
    hue = (d + 0.065 * e).clip(0, 1)
    return patch(points, s, v, hue, G)


def tube(curve, radius, sides=10):
    t = unit(np.gradient(curve, axis=0))
    axis = np.eye(3)[np.abs(t).mean(0).argmin()]
    p = unit(np.cross(t, axis))
    q = np.cross(t, p)
    s, v = uvgrid(len(curve), sides + 1)
    w = np.broadcast_to(radius, len(curve))[:, None, None]
    pts = curve[:, None, :] + w * (
        p[:, None] * np.cos(pi * v[0, :, :, None]) + q[:, None] * np.sin(pi * v[0, :, :, None])
    )
    return patch(pts[None], s, v)


def oval(center, axis, width, length, sides=14, flat=1.0):
    a = unit(np.array(axis))
    b = unit(np.cross(a, np.eye(3)[np.abs(a).argmin()]))
    c = np.cross(a, b)
    s, v = uvgrid(13, sides + 1)
    t = pi * (s[..., None] - 0.5)
    return patch(
        center
        + length * sin(t) * a
        + width * cos(t) * (cos(pi * v[..., None]) * b + flat * sin(pi * v[..., None]) * c),
        s,
        v,
    )


def leaf(origin, az, length, w, lift, bend, phase, k):
    s, v = uvgrid(55, 21)
    direction = polar(az)
    side = polar(az + pi / 2)
    shift = 0.051 * length * sin(pi * s) * sin(phase + 4 * s)
    width = w * (
        0.009 + sin(pi * s ** (0.84 if k == "lily" else 0.8)) ** (0.77 if k == "lily" else 0.80)
    )
    if k != "lily":
        teeth = (s * 26) % 1.0
        width = width * (1 - 0.058 * teeth * v**6 + 0.028 * sin(32 * s + phase))
    angle = lift - bend * s
    z = length * (cos(angle) - cos(lift)) / bend
    x = length * (sin(lift) - sin(angle)) / bend
    z = z + width * (
        0.32 * np.abs(v) ** 0.85
        + 0.19 * sin(5 * s + phase) * v
        + 0.05 * sin(28 * s + phase) * v**4
    )
    pts = origin + x[..., None] * direction + (shift + v * width)[..., None] * side + xyz(0, 0, z)
    return patch(pts, s, v)


def botanical(c, A, i):
    """Build a small number of batched surface groups for the renderer."""
    k = c["case"]
    t = A["age"][i]
    size = A["size"][i]
    P = A["params"]
    B = A["stem"][i]
    R = A["rotation"][i]
    head = B[-1]
    parts = {}

    def add(name, obj, local=False):
        p, uv = obj
        if local:
            p = p @ R.T + head
        parts.setdefault(name, []).append((p, uv))

    for sep in [False, True]:
        ids = (P[:, 6] == 0) == sep
        if not ids.any():
            continue
        add(
            "bract" if sep else k,
            petals(P[ids], A["rz"][i, ids], A["angle"][i, ids], A["grow"][i, ids], size, k, sep),
            True,
        )
    elong = smooth(t / 0.57)
    base = {"lily": 3.25, "rose": 2.55, "dahlia": 3.55}[k] * (0.48 + 0.52 * elong)
    add("stem", tube(B, np.linspace(base * 1.08, base * 0.76, len(B)), 16))
    bulb = {"lily": 9.8, "rose": 11.0, "dahlia": 23.0}[k] * size
    add("stem", oval([0.0, 0.0, -size * 3], [0.0, 0.0, 1.0], bulb, bulb * 0.7, 24), True)
    if k == "lily":
        # Paired pollen sacs on six slightly curved filaments.
        u = smooth((t - 0.31) / 0.58)
        h = (44 + 18 * u) * size
        s = np.linspace(0, 1, 27)
        for f in range(7):
            a = 2 * pi * f / 6 + 0.34
            rad = 0 if f == 6 else size * (3 + s * (1 + 21 * u) + 4 * u * sin(s * pi))
            curve = rad * polar(a) if f == 6 else rad[:, None] * polar(a)
            curve = curve + xyz(
                1.3 * s * s,
                1.4 * sin(s * 3),
                h * s * (1.13 if f == 6 else 0.94 + 0.059 * sin(f * 7)),
            )
            add(
                "pistil" if f == 6 else "filament",
                tube(curve, size * (1.20 if f == 6 else 0.78) * (1 - 0.38 * s)),
                True,
            )
            if f == 6:
                for g in range(3):
                    add(
                        "stigma",
                        oval(
                            curve[-1] + size * 1.05 * polar(g * 2 * pi / 3),
                            [0, 0, 1],
                            size * 1.58,
                            size * 1.65,
                        ),
                        True,
                    )
            else:
                for sign in [-1, 1]:
                    ax = polar(a + 1.1) + [0, 0, 0.52 * sin(f * 5 + 1)]
                    add(
                        "pollen",
                        oval(
                            curve[-1] + sign * size * 0.81 * polar(a),
                            ax,
                            size * 1.04,
                            size * 6.4,
                            16,
                            0.84,
                        ),
                        True,
                    )
    for q in range(c["leaf_count"]):
        j = (
            round((0.20 + 0.68 * q / (c["leaf_count"] - 1)) * 40)
            if k == "lily"
            else round((0.23 + 0.5 * q / (c["leaf_count"] - 1)) * 40)
        )
        az = 2.4 * q + 0.22 if k == "lily" else 0.19 + q * 2.78
        u = smooth((t + 0.095 - 0.021 * q) / 0.54)
        l = (0.49 + 0.51 * u) * (1 - 0.23 * q / c["leaf_count"])
        if k == "lily":
            add(
                "leaf",
                leaf(B[j], az, l * 117, l * 13.2, 1.36 - 0.62 * u, 1.1 + 0.095 * q, q * 4, k),
            )
        else:
            s = np.linspace(0, 1, 13)
            h = l * (40 if k == "rose" else 51)
            direction = polar(az)
            curve = (
                B[j]
                + direction * s[:, None] * h
                + xyz(0, 0, h * (s * (1.4 - 0.93 * u) + 0.15 * sin(pi * s)))
            )
            add("stem", tube(curve, l * (1.24 - 0.62 * s)))
            for pos, ang, L in [(6, -0.95, 41), (6, 0.95, 40), (12, 0, 58)]:
                m = l * L * (1.28 if k == "dahlia" else 1.0)
                add(
                    "leaf",
                    leaf(
                        curve[pos],
                        az + ang,
                        m,
                        m * 0.33,
                        1.13 - 0.66 * u,
                        1.04 + 0.3 * sin(q + ang),
                        q + ang,
                        k,
                    ),
                )
    if k == "rose":
        for q in range(8):
            origin = B[3 + 4 * q]
            s = np.linspace(0, 1, 10)
            curve = (
                origin
                + polar(2.4 * q) * base * (0.6 + 2 * s[:, None])
                + xyz(0, 0, -3.4 * base * s**2)
            )
            add("thorn", tube(curve, base * 0.79 * (1.01 - s) ** 1.3))
    return parts

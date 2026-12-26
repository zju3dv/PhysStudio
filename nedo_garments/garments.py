"""Cut patterns, initial placements, rigid collision meshes and sparse grasp controls. SI, Y up."""

import math
import numpy as np

CASES = ("fold", "hanger", "trousers")
H = 0.0125
BAR = 0.68


def ease(t, a, b):
    u = min(1.0, max(0.0, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


def drape(s, alpha):
    """Pattern coordinates for initial placement and end grips around the bar."""
    r = 0.033
    b = min(abs(s) / r, alpha)
    extra = abs(s) - r * b
    return (
        r * (math.cos(b) - 1) - extra * math.sin(b),
        math.copysign(r * math.sin(b) + extra * math.cos(b), s),
        b * math.copysign(1, s),
    )


def pattern(case):
    pants = case == "trousers"
    assert case in CASES
    vertices, faces, ids, tags, uv = [], [], {}, [], []

    def vid(i, j, side):
        k = abs(i)
        if pants:
            seam = k == 17 or (k == 1 and j <= 54) or (j == 54 and k < 1)
        else:
            seam = (
                (k == 20 and j <= 39) or (k >= 20 and j == 39) or (k >= 7 and j == 54)
            )
        key = (i, j, 0 if seam else side)
        if key in ids:
            return ids[key]
        if pants:
            taper = ease(j, 0, 54)
            x = (
                np.sign(i)
                * H
                * (k + (1 - taper) * (9 - k) * 0.17)
                * (1 - 0.08 * ease(j, 72, 82))
            )
            v = H * (j - 40)
            depth = 0.0032 * (not seam)
            dy, z, theta = 0.0, v, 0.0
            p = (
                x,
                BAR + 0.075 + dy + side * depth * math.cos(theta),
                z + side * depth * math.sin(theta),
            )
        else:
            x = H * i
            neck = math.sqrt(max(0, 1 - (k / 7) ** 2))
            drop = (0.072 if side > 0 else 0.024) * neck
            if case == "hanger":
                # Avoid the vertical tangent at the side of a circular scoop.
                # Bound adjacent row offsets close to the shoulder contact patch.
                drop = (0.052 if side > 0 else 0.021) * max(
                    0, math.cos(min(7, k) * math.pi / 14)
                ) ** 1.38
            v = H * j - (0.22 * max(0, abs(x) - 0.0875) + drop) * ease(j, 35, 54)
            v -= 0.25 * max(0, abs(x) - 0.25) * (1 - ease(j, 39, 54))
            if case == "fold":
                p = (x, 0.0073 + side * 0.0032 * (not seam), 0.32 - v)
            else:
                # Round the shoulder and side seams to accommodate the hanger.
                dist = min(
                    54 - j if k >= 7 else math.hypot(7 - k, 54 - j),
                    math.hypot(max(20 - k, 0), max(0, j - 39)) if j >= 39 else 20 - k,
                )
                depth = 0.044 * math.sin(
                    min(
                        1,
                        dist
                        / (
                            9 - 4.8 * math.exp(-(((j - 39) / 6) ** 2)) * ease(k, 11, 17)
                        ),
                    )
                    * math.pi
                    / 2
                )
                depth *= 1 + 0.15 * math.cos(i * 0.43) * ease(44 - j, 0, 30)
                p = (x, v, side * depth)
        idx = ids[key] = len(vertices)
        vertices.append(p)
        tags.append(key)
        uv.append((x, v))
        return idx

    for side in (1, -1):
        for j in range(82 if pants else 54):
            width = 17 if pants else (32 if j >= 39 else 20)
            for i in range(-width, width):
                if pants and j < 54 and i in (-1, 0):
                    continue
                a, b, c, d = (
                    vid(i + u, j + v, side) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))
                )
                ac = (i + j) % 2 == 0
                if case == "hanger" and j >= 44 and -10 <= i < 10:
                    # Split nonuniform collar quads along the shorter diagonal.
                    ac = math.dist(vertices[a], vertices[c]) <= math.dist(
                        vertices[b], vertices[d]
                    )
                if tags[a][2] == tags[c][2] == 0:
                    ac = False
                if tags[b][2] == tags[d][2] == 0:
                    ac = True
                tris = ((a, b, c), (a, c, d)) if ac else ((a, b, d), (b, c, d))
                faces.extend(f if (side > 0) != pants else f[::-1] for f in tris)
    return dict(
        rest=np.array(vertices, "f"),
        faces=np.array(faces, np.int32),
        tags=np.array(tags, np.int32),
        uv=np.array(uv, "f"),
    )


def collider(case):
    if case == "fold":
        v = [
            (i * 0.79, y, z * 0.64)
            for y in (-0.065, 0.0)
            for z in (-1, 1)
            for i in (-1, 1)
        ]
        quads = [
            (0, 1, 3, 2),
            (4, 6, 7, 5),
            (0, 4, 5, 1),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 5, 7, 3),
        ]
        f = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    else:
        pants = case == "trousers"
        extent = 0.282 if pants else 0.232
        v, f, n = [], [], 24
        for k, x in enumerate(np.linspace(-extent, extent, 65)):
            h = BAR if pants else 0.626 - 0.23 * math.sqrt(x * x + 0.022**2)
            ry, rz = (0.021, 0.021) if pants else (0.017, 0.021)
            scale = 1 if pants else math.sqrt(1 - (max(0, abs(x) - 0.211) / 0.022) ** 2)
            for i in range(n):
                a = 2 * math.pi * i / n
                v.append((x, h + scale * ry * math.cos(a), scale * rz * math.sin(a)))
                if k:
                    u, w = k * n + i, k * n + (i + 1) % n
                    f.extend(((u - n, w - n, w), (u - n, w, u)))
        for i in range(1, n - 1):
            f.extend(((0, i + 1, i), (64 * n, 64 * n + i, 64 * n + i + 1)))
        if not pants:
            # A separate closed ferrule through the neckline. NeDO queries each solid.
            base = len(v)
            for row in range(10):
                for i in range(n):
                    a = 2 * math.pi * i / n
                    v.append(
                        (0.007 * math.cos(a), 0.626 + 0.012 * row, -0.007 * math.sin(a))
                    )
                    if row:
                        u, w = base + row * n + i, base + row * n + (i + 1) % n
                        f.extend(((u - n, w - n, w), (u - n, w, u)))
            end = base + 9 * n
            for i in range(1, n - 1):
                f.extend(((base, base + i + 1, base + i), (end, end + i, end + i + 1)))
    return np.array(v, "f"), np.array(f, np.int32)


def motion(case, t):
    """Rigid displacement, including the initial insertion inside the open neck."""
    if case == "hanger":
        return np.array(
            [
                0.093 * ease(t, 1.45, 2.55)
                - 0.163 * ease(t, 2.65, 3.92)
                + 0.07 * ease(t, 4.25, 5.15),
                -0.095 * (1 - ease(t, 0.08, 1.15))
                + 0.215 * ease(t, 1.15, 2.5)
                - 0.044 * ease(t, 3.2, 4.15),
                0.108 * ease(t, 1.3, 2.32)
                - 0.169 * ease(t, 2.52, 3.73)
                + 0.061 * ease(t, 4.0, 4.98),
            ],
            "f",
        )
    return np.zeros(3, "f")


# Only these four narrow strips of fabric are kinematically constrained.
# All other DOFs, including the fold over the rail, are integrated by NeDO.
FREE_CUFF, FREE_WAIST = 102, 133


def smooth(t, a, b):
    u = max(0.0, min(1.0, (t - a) / (b - a)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def sling(arc):
    # Shallow hanging curve parameterized by arc length.
    return (1 - math.cos(0.71 * arc)) / 0.71, math.sin(0.71 * arc) / 0.71, -0.71 * arc


def initial(asset):
    x = asset["rest"].copy()
    for k, (_, j, side) in enumerate(asset["tags"]):
        y, z, a = sling(H * (int(j) - 40))
        x[k, 1:] = (
            BAR + 0.213 + y + side * 0.0032 * math.cos(a),
            z + side * 0.0032 * math.sin(a),
        )
    return x


def hand(row, t):
    # The approach finishes near the top of the rail. The cuffs lead the
    # waistband. Stop short of vertical so that gravity takes up the last slack.
    s = H * (row - 40)
    y0, z0, a0 = sling(s)
    w = int(row == 82)
    u = smooth(t, 0.18, 2.56)
    a = (1.385 if w else 1.325) * smooth(t, 1.52 + 0.42 * w, 4.08 + 1.22 * w)
    y, z, ang = drape(s, a)
    return (
        BAR + 0.213 + (0.028 - 0.213) * u + y0 * (1 - u) + y - 0.005 * math.sin(a),
        z + (z0 - s) * (1 - u),
        ang + a0 * (1 - u),
    )


def grasp_strip(tags, row, side):
    i, j, _ = tags.T
    return (j == row) & (i * side >= 8) & (i * side <= 11)


def phase(case, frame):
    if case == "fold":
        return (
            "left"
            if frame < 52
            else "right"
            if frame < 106
            else "hem"
            if frame < 166
            else "free"
        )
    return (
        "lift"
        if case == "hanger" and frame < 27
        else (
            "lower"
            if case == "trousers" and frame < FREE_CUFF
            else "waist"
            if case == "trousers" and frame < FREE_WAIST
            else "free"
        )
    )


def grasp(name, tags, current):
    """Return indices and a target function only for the current small set of clips."""
    i, j, s = tags.T
    if name == "free":
        return np.empty(0, int), None
    if name == "lift":
        ids = np.flatnonzero((j == 54) & np.isin(abs(i), [9, 10, 16, 17, 23, 24]))
        return ids, lambda t: current[ids]
    if name in ("lower", "waist"):
        ids = np.flatnonzero(
            np.isin(j, [0, 82] if name == "lower" else [82])
            & (abs(i) >= 8)
            & (abs(i) <= 11)
        )
        start = current[ids].copy()

        def carry(t):
            p = start.copy()
            for row in (0, 82):
                y, z, a = hand(row, t)
                mask = j[ids] == row
                offset = s[ids[mask]] * 0.0032
                p[mask, 1] = y + offset * math.cos(a)
                p[mask, 2] = z + offset * math.sin(a)
            return p

        return ids, carry

    hem = name == "hem"
    sign = -1 if name == "left" else 1
    if hem:
        move = (j == 0) & np.isin(abs(i), [0, 5, 10, 14, 19])
        fixed = (s < 0) & (j == 26) & np.isin(abs(i), [0, 6, 10])
        begin, end, axis, line = 4.67, 6.88, 2, 0.32 - H * 25
    else:
        move = ((i == 20 * sign) & np.isin(j, [0, 7, 15, 23, 31, 39, 54])) | (
            (i == 32 * sign) & np.isin(j, [39, 44, 49, 54])
        )
        fixed = (s < 0) & (i == 11 * sign) & np.isin(j, [0, 9, 18, 27, 36, 44, 51])
        begin, end = (0.24, 2.13) if sign < 0 else (2.43, 4.34)
        axis, line = 0, sign * 0.142
    ids = np.flatnonzero(move | fixed)
    moving = move[ids]
    start = current[ids].copy()
    # Grip a cross-section at its actual measured height, then turn it over.
    height = start[moving, 1]
    pivot = (height.max() + height.min()) * 0.5
    radius = (start[moving, axis] - line) * sign

    def turn(t):
        u = ease(t, begin, end)
        a = math.pi * u
        co, si = math.cos(a), math.sin(a)
        p = start.copy()
        p[moving, axis] = line + sign * (radius * co - (height - pivot) * si)
        p[moving, 1] = (
            pivot
            + (height - pivot) * co
            + radius * si
            + u * ((0.035 if hem else 0.019) + max(0, float(height.max() - 2 * pivot)))
        )
        return p

    return ids, turn

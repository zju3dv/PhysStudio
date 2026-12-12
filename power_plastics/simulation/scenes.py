"""Generate all sites at full resolution, including scheduled future births."""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


def preset(name):
    return json.loads(Path(__file__).with_name("presets.json").read_text())[name]


def stroke(letter):
    def curve(points):
        u = np.arange(len(points))
        return CubicSpline(u, points)(np.linspace(u[0], u[-1], 700))

    def path(*points):
        return np.vstack([np.linspace(a, b, 180) for a, b in zip(points, points[1:])])

    if letter == "S":
        return curve(
            [
                [5.34, -4.6],
                [2.67, -6.64],
                [-2.82, -6.41],
                [-5.39, -3.48],
                [-4.38, -1.64],
                [0.0, 0.0],
                [4.62, 1.76],
                [5.31, 3.81],
                [2.67, 6.58],
                [-2.92, 6.59],
                [-5.25, 4.28],
            ]
        )
    if letter == "I":
        return np.vstack([path((-4.7, y), (4.7, y)) for y in (-6.9, 6.9)] + [path((0, -6.9), (0, 6.9))])
    if letter == "G":
        a = np.linspace(-0.23 * np.pi, -2 * np.pi, 640)
        return np.vstack([np.c_[6.4 * np.cos(a), 6.8 * np.sin(a)], path((6.4, 0.0), (0.52, 0.0))])
    if letter in "PR":
        p = np.vstack(
            [
                path((-4.85, 6.95), (-4.85, -6.85), (0.3, -6.85)),
                curve(
                    [[0.3, -6.85], [4.14, -5.86], [5.3, -3.4], [3.64, -0.55], [0.2, 0.33], [-4.85, 0.33]]
                ),
            ]
        )
        return p if letter == "P" else np.vstack([p, path((0, 0.25), (5.66, 6.95))])
    return np.vstack([path((-6.42, 6.55), (0, -6.66), (6.42, 6.55)), path((-3.79, 2.02), (3.79, 2.02))])


def sample(letter, index, c):
    d = c["spacing"][index]
    h = c["depths"][index]
    if letter == "H":
        # Use symmetric uprights so that the central exposure follows the crossbar.
        z = np.linspace(-c["hlen"], c["hlen"], round(2 * c["hlen"] / d) + 1)
        y = np.linspace(-h / 4, h / 4, 2)
        halfspan = (c["hrows"] - 1) * d / 2
        x = np.linspace(-halfspan, halfspan, c["hrows"])
        posts = [
            np.stack(np.meshgrid(off + x, y, z), axis=-1).reshape(-1, 3)
            for off in [-c["hsep"], c["hsep"]]
        ]
        bar = np.linspace(halfspan - c["hsep"], c["hsep"] - halfspan, c["bridge"] + 2)[1:-1]
        return np.vstack(
            posts + [np.stack(np.meshgrid(bar, y, [-d * 0.5, d * 0.5]), axis=-1).reshape(-1, 3)]
        )
    w = c["widths"][index]
    a = np.arange(-int(11 / d), int(11 / d) + 1) * d
    p = np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)
    r = cKDTree(stroke(letter)).query(p)[0]
    slices = []
    nl = max(1, round(h / d))
    b = 0.32 * min(h, w)
    for y in (np.arange(nl) - 0.5 * (nl - 1)) * d:
        distance = np.hypot(np.maximum(r - 0.5 * w + b, 0.0), max(abs(y) - 0.5 * h + b, 0.0))
        selected = p[distance <= b]
        slices.append(np.c_[selected[:, 0], np.full(len(selected), y), selected[:, 1]])
    return np.vstack(slices)


def letters(c):
    """Release eight extruded, slightly perturbed glyphs at staggered times."""
    rng = np.random.default_rng(c["seed"])
    blocks = []
    for i, L in enumerate("SIGGRAPH"):
        q = sample(L, i, c)
        n = len(q)
        d = c["spacing"][i]
        jitter = c["jitter"] * (0.93 if L == "H" else 1.0)
        q += rng.uniform(-jitter, jitter, q.shape) * d
        a = c["angle"][i]
        t = c["tilt"][i]
        x, y, z = q.T
        u, v = y * np.cos(t) + z * np.sin(t), z * np.cos(t) - y * np.sin(t)
        dx, dz = c["centers"][i]
        pos = np.c_[
            dx + x * np.cos(a) + v * np.sin(a), u + c["heights"][i], dz + v * np.cos(a) - x * np.sin(a)
        ]
        vel = np.tile([0.0, c["velocity"][i], 0.0], (n, 1))
        V = d**3 * rng.uniform(1.0 - c["spread"][i], 1.0 + c["spread"][i], n)
        blocks.append((pos, vel, V, np.ones(n), np.full(n, c["births"][i] * c["stride"])))
    return tuple(np.ascontiguousarray(np.concatenate(row), dtype="f") for row in zip(*blocks))


def flush(c):
    """Fill the bowl, then seed a falling water column and future nozzle disks.

    A section of age a has fallen u0*a + g*a**2/2. Keep the volume flux
    fixed by contracting the radius by sqrt(u0/u) and taking its time
    derivative for the radial velocity. New particles leave axially.
    """
    rng = np.random.default_rng(c["seed"])
    blocks = []
    d = c["spacing"]
    for y in np.arange(d * 0.53, c["depth"], d):
        water = y < c["prefill"]
        grid = np.arange(-14.0, 14.05, d)
        x, z = np.meshgrid(grid, grid)
        radius = np.hypot(x, z)
        mask = radius < (9.78 + 0.8 * y)
        if not water:
            mask &= radius > c["aperture"]
        a = rng.uniform(0.0, 2 * np.pi)
        u, w = x[mask], z[mask]
        n = len(u)
        pos = np.c_[u * np.cos(a) - w * np.sin(a), np.full(n, y), w * np.cos(a) + u * np.sin(a)]
        jitter = 0.06 if water else c["foam_jitter"]
        spread = 0.04 if water else c["spread"]
        pos += d * rng.uniform(-jitter, jitter, (n, 3))
        V = d**3 * rng.uniform(1 - spread, 1 + spread, n)
        blocks.append(
            (pos, np.zeros_like(pos), V, np.full(n, 1000.0 / 77.0 if water else 1.0), np.zeros(n))
        )

    d, period = c["water_dx"], c["period"]
    u0 = d / period
    g = 9.81 * c["dt"] ** 2 / c["h"]
    rings = np.arange(1, c["rings"] + 1)
    counts = 6 * rings
    radii = np.repeat(d * np.sqrt((1 + 3 * rings * rings) / np.pi), counts)
    phase = np.concatenate([np.arange(count) for count in counts])
    k = np.repeat(rings, counts)
    # Last disk of the initial column ends just above the top pool layer.
    top = max(b[0][:, 1].max() for b in blocks if b[3][0] > 2) + 0.72 * d
    age = (np.sqrt(u0 * u0 + 2 * g * (c["source"] - top)) - u0) / g
    first = -int(np.floor(age / period)) * period
    for t in range(first, c["frames"] * c["stride"], period):
        age = max(0, -t)
        u = u0 + g * age
        y = c["source"] - age * (u0 + 0.5 * g * age)
        # Alternate the half-site offset to break up tracks along the jet.
        # Phase affects the birth coordinates only. There is no swirl.
        theta = 2 * np.pi * (phase + k * 0.381966 + 0.5 * ((t // period) % 2)) / np.repeat(counts, counts)
        xz = np.c_[np.r_[0.0, radii * np.cos(theta)], np.r_[0.0, radii * np.sin(theta)]]
        xz *= np.sqrt(u0 / u)
        n = len(xz)
        pos = np.c_[xz[:, 0], np.full(n, y), xz[:, 1]]
        pos += rng.uniform(-1.0, 1.0, pos.shape) * (d * c["jet_jitter"])
        radial = -0.5 * g / u * xz if age else np.zeros_like(xz)
        v = np.c_[radial[:, 0], np.full(n, -u), radial[:, 1]]
        blocks.append((pos, v, np.full(n, d**3), np.full(n, 1000.0 / 77.0), np.full(n, max(0, t))))
    return tuple(np.ascontiguousarray(np.concatenate(items), dtype="f") for items in zip(*blocks))


def palm(c):
    # Relax a volume sample against the rounded cuboid and neighbouring
    # samples. This initializes the material without introducing lattice rows.
    rng = np.random.default_rng(c["seed"])
    d = c["spacing"]
    size = np.array(c["extent"])
    r = c["rounding"]
    inner = size * 0.5 - r
    vol = np.prod(2 * inner) + 2 * r * sum(np.prod(np.delete(2 * inner, i)) for i in range(3))
    vol += np.pi * r**2 * sum(2 * inner) + 4.0 / 3.0 * np.pi * r**3
    n = round(vol / d**3)
    q = rng.uniform(-0.5, 0.5, (2 * n, 3)) * (size - d * 0.55)
    q = q[np.linalg.norm(np.maximum(np.abs(q) - inner, 0.0), axis=1) < r - 0.27 * d][:n]
    V = d**3 * rng.uniform(1.0 - c["spread"], 1.0 + c["spread"], n)
    radius = 0.465 * np.cbrt(V)
    for i in range(24):
        a, b = cKDTree(q).query_pairs(1.13 * d, output_type="ndarray").T
        delta = q[a] - q[b]
        dist = np.linalg.norm(delta, axis=1)
        force = delta * (np.maximum(0.0, radius[a] + radius[b] - dist) / dist)[:, None]
        for j in range(3):
            q[:, j] += 0.271 * (
                np.bincount(a, force[:, j], minlength=n) - np.bincount(b, force[:, j], minlength=n)
            )
        z = np.maximum(np.abs(q) - inner, 0.0)
        h = np.maximum(np.linalg.norm(z, axis=1), 1.0e-9)
        q -= np.sign(q) * z * (np.maximum(0.0, h - r + 0.34 * d) / h)[:, None]
    for a, i, j in [(c["tilt"], 0, 1), (c["roll"], 1, 2), (c["yaw"], 0, 2)]:
        x, y = q[:, i].copy(), q[:, j].copy()
        q[:, i] = x * np.cos(a) + y * np.sin(a)
        q[:, j] = y * np.cos(a) - x * np.sin(a)
    return tuple(
        np.ascontiguousarray(a, dtype="f")
        for a in (q + c["center"], np.tile(c["velocity"], (n, 1)), V, np.ones(n), np.zeros(n))
    )


BUILDERS = {"letters": letters, "flush": flush, "palm": palm}


def initial(cfg):
    """Return positions, velocities, volumes, densities and birth steps."""
    x, v, vol, rho, birth = BUILDERS[cfg["name"]](cfg)
    if birth[0] != 0 or np.any(np.diff(birth) < 0):
        raise ValueError("Birth steps must start at zero and be nondecreasing")
    return dict(x=x, v=v, V=vol, rho=rho, birth=birth)

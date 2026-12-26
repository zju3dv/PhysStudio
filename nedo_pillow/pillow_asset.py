"""Tailoring, closed collider meshes and prescribed handles. All distances in metres, Y up."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pattern:
    length: float
    width: float
    height: float
    axial_power: float
    cross_power: float
    cut: float
    engagement: float
    ease: float
    nx: int
    nz: int
    overhang: float
    friction: float
    release: int


PATTERNS = {
    "sleeve": Pattern(
        0.66, 0.418, 0.136, 4.0, 2.65, 0.790, 0.285, 0.012, 60, 40, 0.069, 0.27, 153
    ),
    "cushion": Pattern(
        0.445, 0.445, 0.158, 3.75, 2.8, 0.595, 0.32, 0.015, 48, 48, 0.071, 0.32, 161
    ),
    "bolster": Pattern(
        0.615, 0.182, 0.182, 9.0, 2.0, 0.882, 0.315, 0.011, 72, 30, 0.158, 0.24, 192
    ),
}
FPS = 24
FRAMES = 192


def ramp(t, a, b):
    x = min(1.0, max(0.0, (t - a) / (b - a)))
    return x * x * (3.0 - 2.0 * x)


def arc(height, width, power, n):
    # Half of a superellipse, sampled uniformly in arc length from -Z to +Z.
    a = np.linspace(0, np.pi, 1025)
    s, c = np.sin(a), -np.cos(a)
    r = (abs(c) ** power + s**power) ** (-1 / power)
    y, z = height * s * r, width * c * r
    y[[0, -1]] = 0.0
    dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(y), np.diff(z)))]
    u = np.linspace(0.0, dist[-1], n + 1)
    return np.stack([np.interp(u, dist, v) for v in (y, z)], axis=-1), dist[-1]


def pillow(p):
    # Pole fans and axial rings. Use extra stations near the steep rounded end caps.
    a, h, w = p.length / 2, p.height / 2, p.width / 2
    hemi, _ = arc(h, w, p.cross_power, 56)
    ring = np.concatenate([hemi[:-1], -hemi[:-1]])
    meridian, _ = arc(h, a, p.axial_power, 100)
    rings = [np.c_[np.full(len(ring), x), ring * (y / h)] for y, x in meridian[1:-1]]
    pts = np.vstack([[-a, 0, 0], *rings, [a, 0, 0]])
    ids = np.arange(1, len(pts) - 1).reshape(-1, len(ring))
    nxt = np.roll(ids, -1, axis=1)
    tri = []
    for i, j, k in [
        (ids[:-1], nxt[:-1], ids[1:]),
        (nxt[:-1], nxt[1:], ids[1:]),
        (ids[0], 0 * ids[0], nxt[0]),
        (ids[-1], nxt[-1], 0 * ids[-1] + len(pts) - 1),
    ]:
        tri.append(np.stack([i, j, k], -1).reshape(-1, 3))
    return pts, np.vstack(tri)


def platform():
    box = np.array(
        [
            [x, y, z]
            for y in (-0.16, 0.0)
            for x, z in ((-1.3, -0.78), (-1.3, 0.78), (1.3, 0.78), (1.3, -0.78))
        ]
    )
    quads = [(3, 2, 1, 0), (4, 5, 6, 7)] + [
        (i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)
    ]
    return box, np.array(
        [(a, b, c) for a, b, c, d in quads] + [(a, c, d) for a, b, c, d in quads]
    )


def tailored_bag(p):
    # Two flat pattern pieces share IDs along both long seams and the short closed seam.
    nx, nz = p.nx, p.nz
    top = np.arange((nx + 1) * (nz + 1)).reshape(nx + 1, nz + 1)
    bottom = top.copy()
    bottom[1:, 1:-1] = top.size + np.arange(nx * (nz - 1)).reshape(nx, nz - 1)
    grid = np.stack([top, bottom])
    n = grid.max() + 1
    rest = np.zeros((n, 3))
    initial = np.zeros_like(rest)
    h, w = p.height / 2 + p.ease, p.width / 2 + p.ease
    profile, breadth = arc(h, w, p.cross_power, nz)
    sections = []
    for i in range(nx + 1):
        u = i / nx
        if i == 0:
            curve = np.c_[
                np.zeros(nz + 1), np.linspace(-breadth / 2, breadth / 2, nz + 1)
            ]
        elif u >= 0.54:
            curve = profile
        else:
            # Preserve the material width through the transition from flat tail to open mouth.
            height = 0.006 + (h - 0.006) * ramp(u, 0.04, 0.54)
            lo, hi = w, breadth / 2
            for _ in range(18):
                mid = (lo + hi) / 2
                curve, length = arc(height, mid, p.cross_power, nz)
                if length > breadth:
                    hi = mid
                else:
                    lo = mid
        sections.append(curve)
    change = np.diff(sections, axis=0)
    dx = np.sqrt((p.cut / nx) ** 2 - (change**2).sum(-1).mean(-1))
    x = np.r_[0.0, np.cumsum(dx)]
    for side, ids in enumerate(grid):
        rest[ids, 0] = np.linspace(0.0, p.cut, nx + 1)[:, None]
        rest[ids, 2] = np.linspace(-breadth / 2, breadth / 2, nz + 1)
        initial[ids, 0] = (x - x[-1])[:, None]
        initial[ids, 1:] = np.asarray(sections) * [1 - 2 * side, 1]
    faces = []
    for side, ids in enumerate(grid):
        for i in range(nx):
            for j in range(nz):
                a, b = ids[i, j : j + 2]
                d, c = ids[i + 1, j : j + 2]
                # At the two closed corners diagonals must run from tip to panel interior.
                ac = (i + j) % 2 == 0
                pair = [(a, b, c), (a, c, d)] if ac else [(a, b, d), (d, b, c)]
                faces.extend([t[::-1] if side else t for t in pair])
    rim = np.r_[top[-1, :-1], bottom[-1, :0:-1]]
    if p is PATTERNS["bolster"]:
        pins = rim[::5]
    else:
        centers = np.round(np.linspace(0, len(rim), 11)[:-1]).astype(int)
        pins = rim[(centers[:, None] + [0, 1]).ravel()]
    return rest, initial, np.asarray(faces), grid, rim, np.sort(pins)


class Asset:
    def __init__(self, case):
        self.case = case
        self.p = p = PATTERNS[case]
        self.rest, bag, self.faces, self.grid, self.rim, self.pins = tailored_bag(p)
        self.core, cf = pillow(p)
        self.table, tf = platform()
        self.body_faces = np.vstack([cf, tf + len(self.core)])
        self.start = (-bag[:, 0].min() - p.length * (1 - p.engagement)) / 2
        self.handles = bag[self.pins].copy()
        self.initial = bag + [self.start, self.pose(0)[0][1], 0.0]
        self.initial[self.pins] = self.targets(0.0)

    def pose(self, t):
        p = self.p
        aligned = ramp(t, 0.35, 3.05)
        yaw = np.deg2rad(11.0) * (1 - aligned) if self.case == "cushion" else 0.0
        co, si = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[co, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, co]])
        travel = ramp(t, 0.32, 5.65)
        gap = 0.023 - 0.012 * ramp(t, 6.38, 7.30)
        origin = np.array(
            [
                (self.start + (0.5 - p.engagement) * p.length * co) * (1 - travel),
                p.height / 2 + gap,
                (0.5 - p.engagement) * p.length * si,
            ]
        )
        return origin, rotation

    def body(self, t):
        origin, rotation = self.pose(t)
        return np.vstack((self.core @ rotation + origin, self.table)).astype(np.float32)

    def targets(self, t):
        p = self.p
        q = self.handles.copy()
        frac = q[:, 2] / (p.width / 2 + p.ease)
        # A light opening lift, a long pull, then slack at the hem or a gathered drawcord.
        lift = ramp(t, 0.04, 0.75) * (1 - ramp(t, 1.15, 2.2))
        q[:, 1] += 0.020 * lift * np.maximum(0.0, q[:, 1] / (p.height / 2 + p.ease))
        if self.case == "cushion":
            progress = np.array(
                [ramp(t, 0.48 + 0.32 * z, 5.84 + 0.63 * z) for z in frac]
            )
            q[:, 0] += 0.019 * frac * ramp(t, 5.7, 6.27) * (1 - ramp(t, 6.27, 6.67))
        else:
            progress = ramp(t, 0.35, 5.84)
        q[:, 0] += self.start + (p.length / 2 + p.overhang - self.start) * progress
        if self.case == "bolster":
            twist = 0.34 * ramp(t, 0.48, 3.3) * (1 - ramp(t, 3.35, 5.9))
            q[:, 1:] = q[:, 1:] @ np.array(
                [[np.cos(twist), np.sin(twist)], [-np.sin(twist), np.cos(twist)]]
            )
            gather = ramp(t, 5.85, 7.48)
            q[:, 1:] *= 1 - 0.78 * gather
            q[:, 0] -= 0.061 * gather
        else:
            close = ramp(t, 5.94, 6.36) if self.case == "sleeve" else ramp(t, 6.45, 6.7)
            q[:, 1] *= 1 - 0.32 * close
        q[:, 1] += self.pose(t)[0][1]
        return q.astype(np.float32)

    def level(self, xyz, t):
        """Implicit surface value for geometric QA only. Negative means inside."""
        p = self.p
        o, r = self.pose(t)
        x, y, z = np.moveaxis(abs((xyz - o) @ r.T), -1, 0)
        cross = (
            (2 * y / p.height) ** p.cross_power + (2 * z / p.width) ** p.cross_power
        ) ** (1 / p.cross_power)
        return ((2 * x / p.length) ** p.axial_power + cross**p.axial_power) ** (
            1 / p.axial_power
        ) - 1

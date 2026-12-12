"""Seed a circular two-material cross section with two rind openings.

The volume is intact across both candidate tear paths. Particle sites on
the surface are sampled explicitly to support Lagrangian remeshing.
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree


def sunflower(n, radius, seed=0):
    i = np.arange(n)
    phi = i * 2.3999632297 + seed
    r = radius * np.sqrt((i + 0.5) / n)
    return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)


def lloyd(x, mask, h, project, iters):
    for _ in range(iters):
        tree = cKDTree(x)
        ids = tree.query_pairs(1.10 * h, output_type="ndarray")
        dx = x[ids[:, 0]] - x[ids[:, 1]]
        delta = np.linalg.norm(dx, axis=1)
        step = dx * (np.maximum(0, h * 1.10 - delta) / (delta + 1.0e-10))[:, None]
        back = np.zeros_like(x)
        for i in range(3):
            back[:, i] = np.bincount(ids[:, 0], step[:, i], minlength=len(x)) - np.bincount(
                ids[:, 1], step[:, i], minlength=len(x)
            )
        x[mask] += back[mask] * 0.23
        project(x)
    return x


def tetrahedralize(x, in_region, h):
    t = Delaunay(x, qhull_options="Qbb Qc Qz Q12").simplices.astype("i")
    q = x[t]
    det = np.einsum("ij,ij->i", q[:, 1] - q[:, 0], np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]))
    # Discard cap slivers and tetrahedra outside nonconvex domains.
    cond = in_region(q.mean(1)) & (np.abs(det) > 1.0e-4 * h**3)
    edges = np.stack([q[:, a] - q[:, b] for a in range(4) for b in range(a)], axis=1)
    cond &= (edges**2).sum(2).max(1) < (2.36 * h) ** 2
    t[det < 0, :2] = t[det < 0, 1::-1]
    return t[cond], np.abs(det[cond]).sum() / 6.0


def pulp(rng, n, r, height):
    volume = np.pi * r * r * height
    h = (volume / n) ** (1.0 / 3.0)
    ns = round(2 * np.pi * r / (0.98 * h))
    ny = max(3, round(height / (0.98 * h)))
    # Explicit contour sites on the cylindrical cut, then the two cut faces.
    a = (np.arange(ns) + np.arange(ny + 1)[:, None] * 0.42) * 2 * np.pi / ns
    circle = np.stack(
        [
            np.cos(a) * r,
            np.broadcast_to(np.linspace(-height / 2, height / 2, ny + 1)[:, None], a.shape),
            np.sin(a) * r,
        ],
        axis=-1,
    ).reshape(-1, 3)
    nf = round(np.pi * (r - 0.7 * h) ** 2 / (1.03 * h) ** 2)
    cap = []
    for i in [-1, 1]:
        u = sunflower(nf, r - 0.84 * h, 2.0 * i)
        cap.append(np.insert(u, 1, i * height / 2.0, axis=1))
    skin = np.concatenate([circle, *cap])
    ni = n - len(skin)
    a = rng.uniform(0.0, np.pi * 2, ni)
    d = np.sqrt(rng.uniform(size=ni)) * (r - h * 0.55)
    body = np.stack(
        [
            d * np.cos(a),
            rng.uniform(-height / 2 + h * 0.55, height / 2 - h * 0.55, ni),
            d * np.sin(a),
        ],
        axis=1,
    )
    x = np.concatenate([skin, body])

    def project(x):
        u = x[len(skin) :]
        rad = np.hypot(u[:, 0], u[:, 2])
        u[:, [0, 2]] *= np.minimum((r - h * 0.56) / rad, 1.0)[:, None]
        u[:, 1] = np.clip(u[:, 1], -height / 2 + h * 0.5, height / 2 - h * 0.5)

    lloyd(x, np.arange(n) >= len(skin), h, project, 16)
    t, v = tetrahedralize(x, lambda p: np.ones(len(p), bool), h)
    return x, t, v


def rind(rng, n, r0, r1, height, start, stop):
    mid = (r1 + r0) * 0.5
    arc = (stop - start) * mid
    h = (arc * (r1 - r0) * height / n) ** (1.0 / 3.0)
    lengths = np.array([r1 - r0, height, arc])
    divisions = np.maximum(np.round(lengths / h).astype("i"), 2)
    target = n
    while np.prod(divisions + 1) > target * 0.95:
        divisions[np.argmax(divisions)] -= 1
    dims = divisions + 1
    ind = np.indices(dims).reshape(3, -1).T
    keep = ((ind == 0) | (ind == divisions)).any(1)
    surf = (ind[keep] / divisions) * lengths
    r = rng.uniform(0.66 * h, lengths - 0.66 * h, size=(n - len(surf), 3))
    x = np.concatenate([surf, r])

    def project(x):
        x[len(surf) :] = np.clip(x[len(surf) :], 0.48 * h, lengths - 0.48 * h)

    lloyd(x, np.arange(n) >= len(surf), h, project, 10)
    t, v = tetrahedralize(x, lambda p: np.ones(len(p), bool), h)
    ang = x[:, 2] / mid + start
    rad = x[:, 0] + r0
    return np.stack([rad * np.cos(ang), x[:, 1] - height * 0.5, rad * np.sin(ang)], axis=1), t, v


def build(out, radius=0.25, thickness=0.024, height=0.026, gap=10.0, a0=145.0, a1=265.0, seed=2020):
    rng = np.random.default_rng(seed)
    r = radius - thickness
    start, end = np.radians([a0, a1])
    half = np.radians(0.5 * gap)
    outer_height = height + 0.0018
    # Match the tetrahedral particle counts reported in Table 1.
    nsmall = round(30000 * ((a1 - a0) - gap) / (360.0 - 2 * gap))
    batches = [
        pulp(rng, 50000, r, height),
        rind(rng, nsmall, r + 0.00025, radius, outer_height, start + half, end - half),
        rind(
            rng,
            30000 - nsmall,
            r + 0.00025,
            radius,
            outer_height,
            end + half,
            start + 2 * np.pi - half,
        ),
    ]
    x = np.concatenate([b[0] for b in batches])
    counts = [len(b[0]) for b in batches]
    t = np.concatenate([b[1] + offset for b, offset in zip(batches, np.cumsum([0] + counts))])
    v = [b[2] for b in batches]
    ids = np.repeat(np.array([0, 1, 1], dtype="i"), counts)
    print(counts, x.shape, t.shape, v, "unconnected", len(x) - len(np.unique(t)))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    np.savez(
        out,
        x=x.astype("f"),
        tet=t.astype("i"),
        ids=ids,
        volume=[v[0], sum(v[1:])],
        shape=[radius, thickness, height, gap, a0, a1],
        seed=seed,
    )

"""Material-space relief for the cut citrus cross section.

Anisotropic power cells create clusters of elongated juice vesicles.
Subdivide only faces near the visible cut and propagate edge midpoints to
their neighbours. This keeps the split topology at every pruning step.
"""
import numpy as np


def receptors(rng, count):
    # Density is approximately homogeneous except very close to the core.
    v = rng.random((count, 7))
    radius = 0.25 * np.sqrt(v[:, 0])
    angle = 2 * np.pi * v[:, 1]
    centers = np.c_[np.cos(angle), np.sin(angle)] * radius[:, None]
    axes = angle + (v[:, 2] - 0.5) * 0.295 + 0.048 * np.sin(11 * angle + 0.7)
    weight = 0.8 + v[:, 3] * 0.45
    transverse = np.c_[-np.sin(axes), np.cos(axes)]
    long = np.c_[np.cos(axes), np.sin(axes)]
    slenderness = 2.60 + v[:, 4] * 3.7
    return centers, transverse * weight[:, None], long * (weight / slenderness)[:, None], v[:, 5:]


def sample(points, table, tree):
    c, side, line, color = table
    x, z = points.T
    dx = (
        0.0012 * np.sin(85 * z - 12 * x)
        + 0.00066 * np.sin(160 * x + 89 * z)
        + 0.00029 * np.sin(465 * z + 304 * x)
    )
    dz = (
        0.00093 * np.sin(113 * x + 32 * z)
        + 0.00059 * np.sin(215 * z - 98 * x)
        + 0.00024 * np.sin(376 * x - 491 * z)
    )
    q = points + np.stack([dx, dz], 1)
    _, idx = tree.query(q, k=48, workers=3)
    r = q[:, None] - c[idx]
    w = np.einsum("ijk,ijk->ij", r, side[idx])
    v = np.einsum("ijk,ijk->ij", r, line[idx])
    dist = np.sqrt(w * w + v * v + 0.80e-6)
    ix = np.argpartition(dist, kth=1, axis=1)[:, :2]
    it = np.arange(len(q))
    id0 = idx[it, ix[:, 0]]
    d1 = dist[it, ix[:, 0]]
    d2 = dist[it, ix[:, 1]]
    depth = 1.0 - d1 / d2
    hue = color[id0]
    ht = (1.0 - np.exp(-depth * 3.5)) * (0.72 + 0.44 * hue[:, 0])
    seam = np.exp(-(d2 - d1) * 1300.0)
    return np.stack([ht, hue[:, 1], seam], 1)


def relief(output, n=1400, seed=97, count=475):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    table = receptors(rng, count)
    tree = cKDTree(table[0])
    a = np.linspace(-0.232, 0.232, n, dtype="d")
    out = np.zeros((n, n, 3), np.float32)
    for i in range(0, n, 32):
        x, z = np.meshgrid(a, a[i : i + 32])
        mask = x * x + z * z < 0.229**2
        if mask.any():
            out[i : i + 32][mask] = sample(np.stack([x[mask], z[mask]], 1), table, tree)
    print("cells", count, "relief", out.shape, out.min((0, 1)), out.max((0, 1)))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez(output, pixels=out, seed=seed, count=count)


# Each pattern is oriented like (a,b,c). Midpoints of ab,bc,ca have
# indices 3,4,5. Neighbour triangles may have one or two split edges.
FANS = (
    ((0, 1, 2),),
    ((0, 3, 2), (3, 1, 2)),
    ((1, 4, 0), (4, 2, 0)),
    ((0, 3, 2), (3, 4, 2), (3, 1, 4)),
    ((2, 5, 1), (5, 0, 1)),
    ((2, 5, 1), (5, 3, 1), (5, 0, 3)),
    ((1, 4, 0), (4, 5, 0), (4, 2, 5)),
    ((0, 3, 5), (1, 4, 3), (2, 5, 4), (3, 4, 5)),
)


def subdivide(a, t, mat, y0):
    # x, X and damage share the same linear interpolation weights.
    eligible = a[:, 4] > y0
    refresh = (mat == 0) & eligible[t].any(axis=1)
    n = len(a)
    left = t.astype(np.int64)
    right = t[:, [1, 2, 0]]
    keys = np.minimum(left, right) * n + np.maximum(left, right)
    all_keys, inv = np.unique(keys.ravel(), return_inverse=True)
    inv = inv.reshape(t.shape)
    sel = np.zeros(len(all_keys), np.bool_)
    sel[inv[refresh].ravel()] = True
    starts = np.where(sel, sel.cumsum(dtype=np.int32) + (n - 1), -1)
    kk = all_keys[sel]
    new = 0.5 * (a[kk // n] + a[kk % n])
    mid = starts[inv]
    code = (mid[:, 0] >= 0) * 1 + (mid[:, 1] >= 0) * 2 + (mid[:, 2] >= 0) * 4
    rows = np.column_stack((t, mid))
    faces = []
    groups = []
    for i, pat in enumerate(FANS):
        m = code == i
        faces.append(rows[m][:, np.asarray(pat)].reshape(-1, 3))
        groups.append(np.repeat(mat[m], len(pat)))
    return np.concatenate([a, new]), np.concatenate(faces), np.concatenate(groups)


def interpolate(x, pixels):
    s = len(pixels)
    u = (np.clip(x, -0.23199, 0.23199) + 0.232) * ((s - 1) / 0.464)
    k = u.astype("i")
    h, j = (u - k).T[:, :, None]
    a, b = k.T
    return (pixels[b, a] * (1.0 - h) + pixels[b, a + 1] * h) * (1.0 - j) + (
        pixels[b + 1, a] * (1.0 - h) + pixels[b + 1, a + 1] * h
    ) * j


def expand(src, pixels, passes=3):
    a = np.column_stack((src["x"], src["X"], src["d"]))
    t = src["tri"]
    mat = src["mat"]
    for i in range(passes):
        a, t, mat = subdivide(a, t, mat, 0.0124)
    x = a[:, :3].copy()
    X = a[:, 3:6]
    body = np.zeros_like(x)
    radial = np.hypot(X[:, 0], X[:, 2])
    good = (radial < 0.2261) & (X[:, 1] > 0.009)
    p = X[good]
    body[good] = interpolate(p[:, [0, 2]], pixels)
    ht = body[good, 0]
    taper = np.minimum(np.maximum(0.0, 0.226 - radial[good]) * 350.0, 1.0)
    m = np.clip((p[:, 1] - 0.009) * 250.0, 0.0, 1.0) * taper * (1.0 - 0.72 * a[good, 6])
    x[good, 1] += (0.0071 * ht - 0.00245) * m
    skin = radial > 0.2261
    # Submillimetre pores, no adjustment to rim seam connectivity.
    u, v, w = X[skin].T
    micro = np.sin(462 * u + 321 * v + 51 * w) * np.sin(146 * w + 52 * u) + 0.52 * np.sin(
        665 * w - 208 * v
    )
    disp = 0.00082 * micro
    x[skin, 1] += disp
    x[skin, 0] += disp * u * 3.3
    x[skin, 2] += disp * w * 3.3
    return dict(x=x, X=X, tri=t, mat=mat, d=a[:, 6], body=body)

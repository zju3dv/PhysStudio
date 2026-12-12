"""Sub-grid wet membrane detail for citrus, derived from separating edge pairs.

This render pass applies no forces to the MPM particles. Exterior seeds
are fixed in material space. Radius tapers according to peak stretch and
never grows back after separation, even under recoil.
"""

import numpy as np


def bind(root, replay, version, out):
    with np.load(root / "assets/orange.npz") as z:
        x = z["x"]
    with np.load(root / "mesh" / version / "orange/history.npz") as z:
        edges = z["failure"]
        start, end = int(z["first"]), int(z["last"])
    edges = edges[edges[:, 0] < 50000]
    p = x[edges[:, :2]]
    center = p.mean(1)
    r = center.copy()
    r[:, 1] = 0.0
    radius = np.linalg.norm(r, axis=1)
    r /= np.maximum(radius[:, None], 1.0e-6)
    e = p[:, 0] - p[:, 1]
    norm = np.linalg.norm(e, axis=1)
    align = np.abs(np.einsum("ij,ij->i", e, r)) / norm
    select = (align > 0.54) & (norm > 0.0031) & (norm < 0.0078) & (center[:, 1] > -0.004)
    rng = np.random.default_rng(527)
    # Finer cohesive strands form in spatial clusters.
    q = center[select]
    score = 0.19 + 0.62 * (
        0.5 + 0.5 * np.sin(74 * q[:, 2] + 38 * q[:, 0] + 0.65 * np.sin(95 * q[:, 0]))
    )
    seed = edges[select]
    seed = seed[rng.random(len(q)) < score]
    v = rng.random((len(seed), 4))
    x0 = x[seed[:, :2]]
    base = np.linalg.norm(x0[:, 0] - x0[:, 1], axis=1)
    rad = 0.00042 + 0.00121 * v[:, 0]
    ext = 0.027 + 0.024 * v[:, 1] + 0.036 * v[:, 2] ** 3
    top = np.zeros_like(rad)
    peak = []
    xyz = []
    for k in range(start, end + 1):
        with np.load(root / replay / "orange" / "frames" / f"{k:04d}.npz") as z:
            y = z["x"][seed[:, :2]]
        top = np.maximum(top, np.linalg.norm(y[:, 0] - y[:, 1], axis=1))
        xyz.append(y)
        peak.append(top)
    state = dict(
        xyz=np.array(xyz),
        peak=np.array(peak),
        r0=rad,
        base=base,
        extension=ext,
        bend=v[:, 3] - 0.5,
        seed=seed,
        start=start,
    )
    print("Citrus membranes", len(seed), "seeds")
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, **state)


def arrays(state, frame):
    k = frame - int(state["start"])
    shift = state["xyz"][k]
    peak = state["peak"][k]
    lens = np.linalg.norm(shift[:, 1] - shift[:, 0], axis=1)
    ext = state["extension"]
    cap = np.clip(1.0 - peak / ext, 0.0, 1.0)
    visible = (frame >= state["seed"][:, 2]) & (cap > 0.007) & (lens > 0.004)
    if not visible.any():
        return None
    q = shift[visible]
    base = state["base"][visible]
    t = state["bend"][visible, None, None]
    L = lens[visible]
    f = (q[:, 1] - q[:, 0]) / L[:, None]
    p = np.cross(f, [0.0, 1.0, 0.0])
    p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1.0e-8)
    b = np.cross(f, p)
    th = np.arange(7) * np.pi * 2 / 7
    u = np.linspace(0.0, 1.0, 8)[None, :, None]
    dx = 4.0 * u * (1.0 - u)
    line = q[:, 0:1] + u * (q[:, 1:2] - q[:, 0:1])
    line += dx * (0.0035 * t * p[:, None] + 0.0026 * b[:, None])
    neck = (1.0 - 0.57 * dx) * (1.0 + 0.67 * t * (2.0 * u - 1.0))
    thickness = (
        state["r0"][visible] * 1.2 * (base / L) ** 0.40 * np.clip(cap[visible] * 3.2, 0.0, 1.0)
    )
    circ = np.cos(th)[None, :, None] * p[:, None] + np.sin(th)[None, :, None] * b[:, None]
    xyz = line[:, :, None, :] + neck[:, :, None, :] * thickness[:, None, None, None] * circ[:, None]
    n, i, j = np.indices((len(q), 7, 7))
    a = n * 56 + i * 7 + j
    c = n * 56 + i * 7 + (j + 1) % 7
    faces = np.stack([a, c, c + 7, a + 7], -1).reshape(-1, 4)
    return xyz.reshape(-1, 3), faces

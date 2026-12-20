"""On-device XPBD shell network. Graph-colored Gauss-Seidel passes, plastic hinges and die contact."""

from itertools import combinations

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})
V = wp.vec3
va = wp.array(dtype=V)
fa = wp.array(dtype=float)
ia = wp.array(dtype=int)


@wp.kernel
def predict(x: va, prev: va, v: va, dt: float, g: float):
    i = wp.tid()
    prev[i] = x[i]
    x[i] = x[i] + dt * (v[i] - V(0.0, 0.0, dt * g))


@wp.kernel
def stretch(
    x: va, ids: wp.array(dtype=wp.vec2i), rest: fa, lam: fa, offset: int, alpha: float
):
    j = wp.tid() + offset
    a = ids[j][0]
    b = ids[j][1]
    d = x[a] - x[b]
    r = wp.max(wp.length(d), 1.0e-8)
    dl = (rest[j] - r - alpha * lam[j]) / (2.0 + alpha)
    lam[j] = lam[j] + dl
    dx = d * (dl / r)
    x[a] = x[a] + dx
    x[b] = x[b] - dx


@wp.kernel
def bend(
    x: va, ids: wp.array(dtype=wp.vec3i), phi: fa, lam: fa, compliance: fa, offset: int
):
    j = wp.tid() + offset
    i = ids[j][0]
    m = ids[j][1]
    k = ids[j][2]
    u = x[i] - x[m]
    w = x[k] - x[m]
    axis = wp.cross(u, w)
    diff = wp.atan2(wp.length(axis), wp.dot(u, w)) - phi[j]
    axis = wp.normalize(axis)
    a = -wp.cross(axis, u) / wp.max(wp.dot(u, u), 1.0e-9)
    c = wp.cross(axis, w) / wp.max(wp.dot(w, w), 1.0e-9)
    b = -a - c
    dl = (-diff - compliance[j] * lam[j]) / (
        wp.dot(a, a) + wp.dot(b, b) + wp.dot(c, c) + compliance[j]
    )
    lam[j] = lam[j] + dl
    x[i] = x[i] + a * dl
    x[m] = x[m] + b * dl
    x[k] = x[k] + c * dl


@wp.kernel
def update_rest(
    x: va,
    ids: wp.array(dtype=wp.vec3i),
    rest: fa,
    orig: fa,
    rate: float,
    yield_angle: float,
    state: fa,
):
    j = wp.tid()
    i = ids[j][0]
    m = ids[j][1]
    k = ids[j][2]
    u = x[i] - x[m]
    w = x[k] - x[m]
    d = wp.atan2(wp.length(wp.cross(u, w)), wp.dot(u, w)) - rest[j]
    rest[j] = rest[j] + rate * (d - wp.clamp(d, -yield_angle, yield_angle))
    wp.atomic_max(state, m, wp.abs(rest[j] - orig[j]))


@wp.kernel
def pairs(grid: wp.uint64, x: va, nn: wp.array2d(dtype=int), counts: ia):
    i = wp.tid()
    query = wp.hash_grid_query(grid, x[i], 0.082)
    cnt = int(0)
    for j in query:
        if i != j and wp.length(x[j] - x[i]) < 0.081 and cnt < 32:
            nn[i, cnt] = j
            cnt += 1
    counts[i] = cnt


@wp.kernel
def collide(x: va, y: va, nn: wp.array2d(dtype=int), counts: ia, r: float):
    i = wp.tid()
    p = x[i]
    dx = V()
    for k in range(counts[i]):
        d = p - x[nn[i, k]]
        q = wp.max(1.0e-8, wp.length(d))
        if q < 2.0 * r:
            dx = dx + d * ((r - 0.5 * q) / q)
    y[i] = p + dx


@wp.kernel
def cap(y: va, row: int, n: int, gap: fa, load: fa, cent: va):
    s = wp.tid()
    start = s * (n - row)
    c = V()
    for i in range(row):
        c += y[start + i]
    c = c / float(row)
    if s == 1:
        push = wp.max(c[2] + 0.081 - gap[0], 0.0)
        c[2] = c[2] - push
        load[0] = load[0] + push * float(row)
    else:
        c[2] = 0.078
    cent[s] = c


@wp.kernel
def dies(
    y: va,
    x: va,
    ref: va,
    last: va,
    cent: va,
    row: int,
    n: int,
    gap: fa,
    load: fa,
    r: float,
    can: int,
):
    i = wp.tid()
    p = y[i]
    if can == 1 and (i < row or i >= n - row):
        s = int(0)
        if i >= n - row:
            s = 1
        x[i] = cent[s] + V(ref[i][0], ref[i][1], 0.0)
    else:
        lo = r
        hi = gap[0] - r
        if can == 1:
            q = p - cent[0]
            u = p - cent[1]
            if q[0] * q[0] + q[1] * q[1] < 0.5041:
                lo = 0.077
            if u[0] * u[0] + u[1] * u[1] < 0.451584:
                hi = cent[1][2]
        d = p[2] - wp.clamp(p[2], lo, hi)
        if d > 0.0 and hi == gap[0] - r:
            wp.atomic_add(load, 0, d)
        lim = wp.abs(d) * 0.46
        p[0] = p[0] - wp.clamp(p[0] - last[i][0], -lim, lim)
        p[1] = p[1] - wp.clamp(p[1] - last[i][1], -lim, lim)
        p[2] = p[2] - d
        x[i] = p


@wp.kernel
def advance(x: va, prev: va, v: va, factor: float):
    i = wp.tid()
    v[i] = (x[i] - prev[i]) * factor


def coloring(edges, n):
    """Batch constraints so no two in a batch write to the same particle."""
    used = [set() for _ in range(n)]
    groups = []
    for j, t in enumerate(edges):
        taken = set().union(*(used[i] for i in t))
        c = 0
        while c in taken:
            c += 1
        if c == len(groups):
            groups.append([])
        groups[c].append(j)
        for i in t:
            used[i].add(c)
    ranges = []
    m = 0
    for group in groups:
        ranges.append((m, len(group)))
        m += len(group)
    return np.concatenate(groups), ranges


def simulate(p, e, layers, gaps, can, settings):
    """Advance a complete shell network at fixed resolution for the requested frame prefix."""
    wp.init()
    device = "cuda:0"
    wp.set_device(device)
    n = len(p)
    row = n // layers
    edges = list(map(tuple, e))
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    hs = []
    alpha = []
    steps = settings["substeps"]
    scale = (steps / 9) ** 2
    # Connect adjacent sections and add axial and in-section hinge triplets.
    for i in range(n - row):
        edges.append((i, i + row))
        for j in adj[i]:
            if not can or (j - i + row) % row == 1:
                edges.append((i, j + row))
        if i >= row:
            hs.append((i - row, i, i + row))
            alpha.append(780 if can else 65)
    for m, nei in enumerate(adj):
        for i, j in combinations(nei, 2):
            hs.append((i, m, j))
            alpha.append(550 if can else (50 if len(nei) > 2 else 25))
    order, eranges = coloring(edges, n)
    E = np.array(edges, "i")[order]
    order, hranges = coloring(hs, n)
    B = np.array(hs, "i")[order]
    al = np.array(alpha)[order] * scale
    a = p[B[:, 0]] - p[B[:, 1]]
    b = p[B[:, 2]] - p[B[:, 1]]
    phi = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
    lengths = np.linalg.norm(p[E[:, 0]] - p[E[:, 1]], axis=1)

    def ar(v, dtype=float):
        return wp.array(v, dtype=dtype, device=device)

    def zeros(k, dtype=float):
        return wp.zeros(k, dtype=dtype, device=device)

    x = ar(p, V)
    ref = ar(p, V)
    prev = zeros(n, V)
    vel = zeros(n, V)
    tmp = zeros(n, V)
    eids = ar(E, wp.vec2i)
    r = ar(lengths)
    el = zeros(len(E))
    hids = ar(B, wp.vec3i)
    rest = ar(phi)
    orig = ar(phi)
    hl = zeros(len(B))
    co = ar(al)
    nn = zeros((n, 32), int)
    counts = zeros(n, int)
    load = zeros(1)
    cent = zeros(2, V)
    gap = zeros(1)
    strain = zeros(n)
    grid = wp.HashGrid(64, 64, 64, device=device)
    grid.build(x, 0.083)
    dt = 1 / (settings["fps"] * steps)
    rad = 0.013 if can else 0.030

    def run(kernel, num, *args):
        wp.launch(kernel, dim=num, inputs=list(args), device=device)

    nit = settings["iterations"]

    # Each substep resets XPBD multipliers. Plastic rest angles persist.
    def step():
        el.zero_()
        hl.zero_()
        strain.zero_()
        run(predict, n, x, prev, vel, dt, 1.4 if can else 13.0)
        grid.build(x, 0.083)
        run(pairs, n, grid.id, x, nn, counts)
        for it in range(nit):
            if it < (22 if can else 16):
                for off, num in hranges:
                    run(bend, num, x, hids, rest, hl, co, off)
            for sweep in range(3 if can else 1):
                for off, num in eranges if (it + sweep) % 2 else eranges[::-1]:
                    run(
                        stretch,
                        num,
                        x,
                        eids,
                        r,
                        el,
                        off,
                        (0.00002 if can else 0.006) * scale,
                    )
            run(collide, n, x, tmp, nn, counts, rad)
            if can:
                run(cap, 2, tmp, row, n, gap, load, cent)
            run(dies, n, tmp, x, ref, prev, cent, row, n, gap, load, rad, int(can))
        run(
            update_rest,
            len(B),
            x,
            hids,
            rest,
            orig,
            1 - (0.84 if can else 0.74) ** (9 / steps),
            0.092 if can else 0.085,
            strain,
        )
        run(advance, n, x, prev, vel, 0.92 ** (9 / steps) / dt)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device) as capgraph:
        step()
    frames = []
    diag = []
    st = []
    for f, g in enumerate(gaps):
        load.zero_()
        for sub in range(steps):
            gap.fill_(
                float(
                    g if not f else gaps[f - 1] + (g - gaps[f - 1]) * (sub + 1) / steps
                )
            )
            wp.capture_launch(capgraph.graph)
        q = x.numpy()
        frames.append(q)
        st.append(strain.numpy())
        err = abs(np.linalg.norm(q[E[:, 0]] - q[E[:, 1]], axis=1) / lengths - 1)
        diag.append(
            [
                load.numpy()[0] / (dt * dt * steps),
                abs(rest.numpy() - phi).mean(),
                err.max(),
            ]
        )
        if not np.isfinite(q).all() or np.abs(q).max() >= 5:
            raise FloatingPointError(f"Shell divergence at frame {f}")
        if f % 30 == 0:
            print("Warp frame", f, diag[-1], flush=True)
    return np.array(frames), np.array(diag), np.array(st)

"""Estimate sand escape from consecutive snapshots of the Dynamic Duo cloth.

Run with python -m dynamic_duo.sand_audit RUN [...]
Stable particle row IDs and equal masses are required. Uses x_internal,
never the render-only CCD output. Piecewise linear trajectories can miss
subframe recrossings. The cap of each hole is a virtual oriented triangle
fan, and the outer boundary is extended vertically above each rim segment.
These proxies can fold or overlap. A downward crossing means front-to-back
relative to a moving cap, even if the entire cloth is rising. The additional
below-cloth test is conservative and may miss grains still in flight. J is
the stored deformation determinant, not a measure of escaped mass.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def boundary_loops(rest, faces):
    """Order the exterior first, then vents. Point all cap normals up at rest."""
    edges = np.stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()), axis=1)
    _, ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True,
                               return_index=True)
    rim = edges[ids[counts == 1]]
    # Some rasterized holes touch at isolated vertices. The oriented
    # boundary has cloth on its left. Take the rightmost continuation
    # at these junctions so each void retains its own clockwise loop.
    outgoing = {}
    for i, j in rim:
        outgoing.setdefault(i, []).append(j)
    nxt = {}
    for i, j in rim:
        a = rest[j, :2] - rest[i, :2]

        def turn(k):
            b = rest[k, :2] - rest[j, :2]
            return np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)

        nxt[i, j] = (j, min(outgoing[j], key=turn))
    if len(nxt) != len(rim) or set(nxt) != set(nxt.values()):
        raise ValueError("Cannot separate boundary loops by rest-plane turning angle")
    loops = []
    while nxt:
        edge = next(iter(nxt))
        loop = []
        while edge in nxt:
            loop.append(edge[0])
            edge = nxt.pop(edge)
        xy = rest[loop, :2]
        signed = np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))
        loops.append((abs(signed), np.array(loop if signed > 0 else loop[::-1])))
    return [loop for _, loop in sorted(loops, key=lambda a: -a[0])]


def surface(x, loops):
    """One virtual facet per directed edge. Group 0 is the outer rim."""
    pieces = []
    for j, loop in enumerate(loops):
        a = x[loop]
        b = np.roll(a, -1, axis=0)
        # For rim edges, use a vertical vector pointing down, so that
        # separation is positive on the inside of the CCW loop.
        c = a - [0., 0., 1.] if j == 0 else np.broadcast_to(a.mean(0), a.shape)
        pieces.append(np.stack((a, b, c), axis=1))
    return np.concatenate(pieces)


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def candidates(p, q, start, end, groups):
    # Index swept particle centers projected to xy, then prune in xyz.
    lo, hi = np.minimum(start, end).min(1), np.maximum(start, end).max(1)
    lo[groups == 0, 2] = np.minimum(start, end)[groups == 0, :2, 2].min(1)
    hi[groups == 0, 2] = np.inf
    mid = (p[:, :2] + q[:, :2]) / 2
    r = np.linalg.norm((hi[:, :2] - lo[:, :2]) / 2, axis=1)
    r += np.linalg.norm(mid - p[:, :2], axis=1).max() + 1.e-12
    hits = cKDTree(mid).query_ball_point((hi[:, :2] + lo[:, :2]) / 2, r)
    j = np.repeat(np.arange(len(hits)), [len(h) for h in hits])
    i = np.concatenate(hits).astype(int)
    keep = ((np.maximum(p[i], q[i]) >= lo[j]) & (np.minimum(p[i], q[i]) <= hi[j])).all(1)
    return i[keep], j[keep]


def crossings(p, q, start, end, groups):
    """All negative-going roots of the moving point-plane cubic in (0,1]."""
    i, j = candidates(p, q, start, end, groups)
    if not len(i):
        return
    a, b, c = start[j].transpose(1, 0, 2)
    da, db, dc = (end[j] - start[j]).transpose(1, 0, 2)
    x, dx = p[i] - a, q[i] - p[i] - da
    u, du, v, dv = b - a, db - da, c - a, dc - da
    n0 = np.cross(u, v)
    n1 = np.cross(du, v) + np.cross(u, dv)
    n2 = np.cross(du, dv)
    coeff = [dot(x, n0), dot(dx, n0) + dot(x, n1), dot(dx, n1) + dot(x, n2), dot(dx, n2)]
    _, B, C, D = coeff
    # Split at all real critical points for monotone root brackets.
    disc = C * C - 3 * D * B
    root = np.sqrt(np.maximum(disc, 0.))
    denom = -C - np.copysign(root, C)
    left = np.divide(denom, 3 * D, out=np.zeros_like(C), where=(D != 0) & (disc >= 0))
    right = np.divide(B, denom, out=np.zeros_like(C), where=(denom != 0) & (disc >= 0))
    cuts = np.sort(np.clip([np.zeros_like(B), left, right, np.ones_like(B)], 0., 1.), axis=0)

    def value(t, k):
        A, B, C, D = (col[k] for col in coeff)
        return A + t * (B + t * (C + t * D))

    for lo, hi in zip(cuts[:-1], cuts[1:]):
        k = np.flatnonzero((value(lo, slice(None)) > 0) & (value(hi, slice(None)) <= 0))
        if not len(k):
            continue
        l, h = lo[k], hi[k]
        for _ in range(21):
            m = (l + h) * .5
            pos = value(m, k) > 0.
            l, h = np.where(pos, m, l), np.where(pos, h, m)
        t = ((l + h) * .5)[:, None]
        X, U, V = x[k] + t * dx[k], u[k] + t * du[k], v[k] + t * dv[k]
        N = np.cross(U, V)
        area = dot(N, N)
        s, r = dot(np.cross(X, V), N), dot(np.cross(U, X), N)
        is_rim = groups[j[k]] == 0
        ok = (area > 1.e-24) & (s >= 0) & (s <= area)
        ok &= np.where(is_rim, r <= 0, (r >= 0) & (s + r <= area))
        yield i[k[ok]], groups[j[k[ok]]], t[ok, 0]


def quantiles(x):
    if not x.size:
        return None
    levels = [0, 1, 50, 90, 95, 99, 99.9, 100]
    return {f'p{p}': float(v) for p, v in zip(levels, np.percentile(x, levels))}


def audit(path):
    cfg = json.loads((path / "config.json").read_text())
    files = sorted((path / "frames").glob("[0-9][0-9][0-9][0-9][0-9].npz"))
    if not files or [int(f.stem) for f in files] != list(range(len(files))):
        raise ValueError("Need a contiguous sequence starting at 0")
    with np.load(path / 'static.npz') as geom:
        rest = geom['rest']
        loops = boundary_loops(rest, geom['faces'])
        corner = geom['pins'] & (rest[:, 0] > 0) & (rest[:, 1] < 0)
    if len(loops) != cfg['vents'] + 1:
        raise ValueError("Unexpected number of vent boundaries")
    groups = np.repeat(np.arange(len(loops)), list(map(len, loops)))
    n, release = cfg['initial'], cfg['release']
    first = np.full((len(loops), n), np.inf)
    below = np.full(n, np.inf)
    times, zs, js = [], [], []
    unpinned = None
    falling = np.full(n, np.inf)
    for f in files:
        with np.load(f) as data:
            t = float(data['t'])
            q = data['x_internal'].astype(float)
            mesh = data['fem']
            js.append(data['J'])
            if unpinned is None and not data['pinned'][corner].any():
                unpinned = t
        if q.shape != (n, 3):
            raise ValueError("Particle IDs must be stable")
        end = surface(mesh, loops)
        if times:
            for i, group, alpha in crossings(p, q, start, end, groups):
                event = times[-1] + alpha * (t - times[-1])
                np.minimum.at(first, (group, i), event)
                down = (group != 0) & (q[i, 2] < p[i, 2])
                np.minimum.at(falling, i[down], event[down])
        low = q[:, 2] < mesh[:, 2].min() - cfg['spacing']
        below[low] = np.minimum(below[low], t)
        times.append(t)
        zs.append(float(mesh[corner, 2].mean()))
        p, start = q, end
    first_hole = first[1:].min(0)
    first_edge = first[0]

    def count(mask):
        num = int(mask.sum())
        return dict(grains=num, fraction=num / n)

    def event_stats(stamp):
        vals = stamp[np.isfinite(stamp)]
        return dict(**count(np.isfinite(stamp)), before_release=int((vals <= release).sum()),
                    after_release=int((vals > release).sum()),
                    first_s=float(vals.min()) if len(vals) else None,
                    median_s=float(np.median(vals)) if len(vals) else None,
                    last_s=float(vals.max()) if len(vals) else None)

    confirmed = np.isfinite(below)
    vent = confirmed & (first_hole <= below) & (first_hole < first_edge)
    edge = confirmed & (first_edge <= below) & (first_edge < first_hole)
    z = np.asarray(zs)
    after = np.array(times) >= release
    drop = None
    if after.any():
        # The corner is pinned at its lift plateau until release. Interpolating
        # through the first unpinned sample would bias this reference height.
        before = np.flatnonzero(np.asarray(times) <= release)
        if len(before) and times[before[-1]] >= cfg['lift_end']:
            z0 = z[before[-1]]
        else:
            z0 = np.interp(release, times, z)
        drop = dict(z_at_release_m=float(z0), max_m=float(z0 - z[after].min()),
                    final_m=float(z0 - z[-1]), lowest_at_s=times[np.flatnonzero(after)[np.argmin(z[after])]])
    return dict(run=str(path), frames=len(files), last_t_s=times[-1],
                complete=len(files) == cfg['frames'], initial_grains=n,
                shared_rim_vertices=int((np.bincount(np.concatenate(loops)) > 1).sum()),
                max_snapshot_interval_s=float(np.diff(times).max(initial=0.)),
                release_s=release, first_unpinned_sample_s=unpinned, corner_drop=drop,
                vent_crossings=event_stats(first_hole), edge_crossings=event_stats(first_edge),
                vent_world_descending=count(np.isfinite(falling)),
                per_vent=[dict(rest_xy_m=rest[loop, :2].mean(0).tolist(),
                               **event_stats(stamps)) for loop, stamps in zip(loops[1:], first[1:])],
                both_routes=count(np.isfinite(first_hole) & np.isfinite(first_edge)),
                below_cloth=dict(total=count(confirmed), vent_first=count(vent), edge_first=count(edge),
                                 unclassified=count(confirmed & ~(vent | edge)),
                                 at_last_sample=count(low),
                                 vent_timing=event_stats(np.where(vent, first_hole, np.inf)),
                                 edge_timing=event_stats(np.where(edge, first_edge, np.inf))),
                J_at_last=quantiles(js[-1]), J_all_samples=quantiles(np.concatenate(js)),
                J_last_above_2=count(js[-1] > 2), J_last_confirmed_below=quantiles(js[-1][confirmed]),
                J_last_others=quantiles(js[-1][~confirmed]),
                J_last_no_crossings=quantiles(js[-1][~np.isfinite(first.min(0))]),
                note="Sampled x_internal. Unique IDs per route. Earliest outward crossing before first sample one spacing below the cloth assigns a confirmed route. Moving virtual caps and rim curtains can fold.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([audit(path) for path in args.paths], indent=2, allow_nan=False))

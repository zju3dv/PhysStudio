"""Closure, orientation, volume and inlet continuity of the jet."""
import numpy as np


def topology(tri):
    """Pair directed edges using the exact coordinates the renderer receives."""
    points = tri.reshape(-1, 3)
    order = np.lexsort(points.T)
    sorted_points = points[order]
    distinct = np.any(sorted_points[1:] != sorted_points[:-1], axis=1)
    ids = np.empty(len(points), dtype=np.int64)
    ids[order] = np.cumsum(np.r_[True, distinct])
    a = ids.reshape(-1, 3)
    b = np.roll(a, -1, axis=1)
    # Encode the sorted endpoint ids and one orientation bit. Each edge must
    # occur exactly twice, once with each orientation.
    code = ((np.minimum(a, b) << 32) | (np.maximum(a, b) << 1) | (a > b)).ravel()
    code.sort()
    edge = code >> 1
    starts = np.r_[0, np.flatnonzero(edge[1:] != edge[:-1]) + 1, len(edge)]
    count = np.diff(starts)
    pairs = starts[:-1][count == 2]
    return dict(
        open_edges=int((count == 1).sum()),
        nonmanifold_edges=int((count > 2).sum()),
        winding_errors=int((code[pairs] == code[pairs + 1]).sum()),
    )


def audit(tri, normals, target):
    if not len(tri) or not np.isfinite(tri).all() or not np.isfinite(normals).all():
        raise ValueError("Empty or nonfinite water geometry")
    a, b, c = tri.astype(np.float64).transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    volume = np.sum(a * face) / 6.0
    # A smooth density gradient can differ from the flat triangle normal
    # around a saddle point. Ray entry/exit uses geometric winding.
    opposing = (face * normals.mean(axis=1)).sum(axis=1) < 0
    return dict(
        faces=len(tri),
        volume=float(volume),
        target=float(target),
        relative_error=float(volume / target - 1),
        normal_error=float(np.max(np.abs(np.linalg.norm(normals, axis=2) - 1))),
        zero_area=int((np.sum(face * face, axis=1) == 0).sum()),
        opposing_gradients=int(opposing.sum()),
        **topology(tri),
    )


def profile(tri, lo, hi):
    # Include every face whose Y interval touches the slab. Their minimum
    # projected vertex radius minus their longest projected edge bounds the
    # distance of any point of that surface from the axis.
    y = tri[:, :, 1]
    candidates = tri[(y.max(axis=1) >= lo) & (y.min(axis=1) <= hi)].astype(float)
    x, z = candidates[:, :, 0], candidates[:, :, 2]
    r = np.hypot(x, z)
    edge = np.hypot(x - np.roll(x, 1, axis=1), z - np.roll(z, 1, axis=1))
    bound = float(np.maximum(0.0, (r.min(axis=1) - edge.max(axis=1)).min()))
    # Intersect the vertical ray near the axis using projected barycentric
    # coordinates. A tiny transverse offset avoids grid-aligned mesh edges.
    upper = tri[y.max(axis=1) >= lo].astype(float)
    x, y, z = upper.transpose(2, 0, 1)
    x = x - 1.387e-6
    z = z + 2.013e-6
    wedges = np.roll(x, 1, axis=1) * np.roll(z, -1, axis=1) - np.roll(x, -1, axis=1) * np.roll(
        z, 1, axis=1
    )
    inside = (wedges.min(axis=1) > 0.0) | (wedges.max(axis=1) < 0.0)
    crossings = np.sort(np.sum(wedges[inside] * y[inside], axis=1) / wedges[inside].sum(axis=1))
    marks = np.concatenate(([lo], crossings[(crossings > lo) & (crossings < hi)], [hi]))
    mids = 0.5 * (marks[1:] + marks[:-1])
    occupied = (len(crossings) - np.searchsorted(crossings, mids)) % 2 == 1
    gap = float(np.diff(marks)[~occupied].sum())
    return dict(
        axis_gap=gap,
        filled_radius_lower_bound=bound if gap == 0.0 else 0.0,
        min_vertex_radius=float(r.min()),
        max_vertex_radius=float(r.max()),
    )

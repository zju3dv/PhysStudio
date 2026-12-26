"""Read-only checks. With no argument, check the three input meshes and handles."""

import argparse
import json
from pathlib import Path
import numpy as np

from pillow_asset import Asset, PATTERNS, FPS, FRAMES


def topology(x, faces, boundary=()):
    a, b, c = x[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    assert np.linalg.norm(cross, axis=1).min() > 1e-10
    if not len(boundary):
        assert (cross * a).sum() > 0, "Inverted closed collider"
    e = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    assert counts.max() <= 2 and len(np.unique(e, axis=0)) == len(e)
    loop = np.stack([boundary, np.roll(boundary, 1)], -1)
    assert set(map(tuple, edges[counts == 1])) == set(map(tuple, np.sort(loop, 1)))
    assert len(x) - len(edges) + len(faces) == (1 if len(boundary) else 2)
    return edges


def probes(x, f, edges):
    return np.vstack((x, x[f].mean(1), x[edges].mean(1)))


def inspect_asset(a):
    edges = topology(a.initial, a.faces, a.rim)
    topology(a.rest, a.faces, a.rim)
    topology(a.core, a.body_faces[:-12])
    topology(a.table, a.body_faces[-12:] - len(a.core))
    assert np.array_equal(np.intersect1d(a.rim, a.pins), a.pins)
    assert np.allclose(a.initial[a.pins], a.targets(0))
    assert np.max(np.abs(a.level(a.body(0)[:-8], 0))) < 1.0e-5
    assert a.level(probes(a.initial, a.faces, edges), 0).min() > 0.0
    assert a.initial[:, 1].min() > 0.0045

    def lengths(x):
        return np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1)

    ratios = lengths(a.initial) / lengths(a.rest)
    assert ratios.min() > 0.85 and ratios.max() < 1.1
    gap, floor, motion = np.inf, np.inf, 0
    previous = a.targets(0.0)
    for i in range(min(FRAMES - 1, a.p.release) * 12 + 1):
        t = i / (12 * FPS)
        points = a.targets(t)
        # The intersected ellipsoid norms are 1/min(half axes) Lipschitz.
        gap = min(gap, a.level(points, t).min() * a.p.height / 2)
        floor = min(floor, points[:, 1].min())
        motion = max(motion, np.linalg.norm(points - previous, axis=1).max())
        previous = points
    assert gap > 0 and floor > 0.0045 and motion < 0.002
    print(
        f"{a.case}: {len(a.rest)} vertices, {len(a.faces)} faces, single {len(a.rim)}-edge opening,"
        f" initial edge ratio [{ratios.min():.4f}, {ratios.max():.4f}],"
        f" handle floor gap {floor * 1000:.2f} mm, core clearance bound {gap * 1000:.2f} mm,"
        f" max step {motion * 1000:.2f} mm"
    )
    return edges


def triangle_clearance(a, v, t):
    """Conservative separation certificate from the tangent planes of a convex mixed norm."""
    origin, rotation = a.pose(t)
    p = a.p
    scale = np.array([p.length, p.height, p.width]) / 2
    xyz = ((v - origin) @ rotation.T)[a.faces] / scale
    c = xyz.mean(1)
    x, y, z = np.abs(c).T
    q, r = p.axial_power, p.cross_power
    cross = (y**r + z**r) ** (1 / r)
    level = (x**q + cross**q) ** (1 / q)
    normal = np.stack(
        [
            x ** (q - 1),
            y ** (r - 1) * cross ** (q - r),
            z ** (r - 1) * cross ** (q - r),
        ],
        -1,
    )
    normal *= np.sign(c) / np.maximum(level[:, None], 1.0e-12) ** (q - 1)
    # Each vertex projection exceeds one iff the whole face clears this supporting plane.
    margin = np.einsum("fij,fj->fi", xyz, normal).min(1) - 1.0
    return (
        np.min(margin / np.maximum(np.linalg.norm(normal / scale, axis=1), 1.0e-12))
        * 1000
    )


def inspect_take(path):
    meta = json.loads((path / "metrics.json").read_text())
    traces = json.loads((path / "traces.json").read_text())
    assert meta["status"] in ("smoke", "complete") and meta["fps"] == FPS
    n = meta["frames"]
    assert meta["status"] == ("complete" if n == FRAMES else "smoke")
    assert len(meta["per_frame"]) == n and len(meta["checkpoint_sha256"]) == 64
    assert all(len(t["values"]) == n and np.isfinite(t["values"]).all() for t in traces)
    assert any(energy["terms"] for energy in meta["energies"]) or (
        n == 1 and meta["steps"] == 0
    )
    a = Asset(meta["case"])
    edges = inspect_asset(a)
    worst = (np.inf, None)
    separation = (np.inf, None)
    with np.load(path / "states.npz", allow_pickle=False) as d:
        assert (
            str(d["case"]) == a.case
            and str(d["checkpoint_sha256"]) == meta["checkpoint_sha256"]
        )
        assert np.array_equal(d["faces"], a.faces) and np.array_equal(d["grid"], a.grid)
        assert np.array_equal(d["body_faces"], a.body_faces[:-12])
        assert np.array_equal(d["pins"], a.pins)
        assert np.allclose(d["times"], np.arange(n) / FPS)
        assert np.array_equal(
            d["saved_steps"], (meta["warmup_frames"] + np.arange(n)) * meta["substeps"]
        )
        assert np.array_equal(d["held"], np.arange(n) <= a.p.release)
        vs, bs = d["positions"], d["body_positions"]
        assert vs.shape == (n, len(a.rest), 3) and bs.shape == (n, len(a.core), 3)
        assert np.isfinite(vs).all() and np.isfinite(bs).all()
        if n > 1:
            free = np.setdiff1d(np.arange(len(a.rest)), a.pins)
            assert np.max(np.abs(vs[-1, free] - vs[0, free])) > 1.0e-6
        for i, (v, b) in enumerate(zip(vs, bs)):
            t = i / FPS
            assert np.allclose(b, a.body(t)[:-8], atol=1.0e-6)
            val = a.level(probes(v, a.faces, edges), t).min()
            separation = min(separation, (triangle_clearance(a, v, t), i))
            if val < worst[0]:
                worst = (val, i)
    print("NeDO peaks", meta["peaks"])
    print(
        f"Lowest implicit core level {worst[0]:.6f} at frame {worst[1]} (negative is inside)"
    )
    print(
        f"Triangle/core separation bound {separation[0]:.3f} mm at frame {separation[1]}"
    )
    print("Final trace values", {tr["label"]: tr["values"][-1] for tr in traces})
    if worst[0] < 0 or meta["peaks"]["body_depth_mm"] > 0:
        raise RuntimeError("Review possible intersections in this take")
    if separation[0] <= 0:
        raise RuntimeError("Tangent plane check inconclusive for one or more triangles")
    print(f"Checked {n} saved samples ({meta['status']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.out:
        inspect_take(args.out)
    else:
        for name in PATTERNS:
            inspect_asset(Asset(name))

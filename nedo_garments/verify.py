"""Blender background audit of raw saved triangles and run metadata. Read-only."""

import json
import sys
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from garments import pattern, collider, motion, phase, grasp


def boundary_count(faces):
    edges = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            assert (u, v) not in edges, "Duplicate directed edge"
            edges.add((u, v))
    border = [(u, v) for u, v in edges if (v, u) not in edges]
    next_id = dict(border)
    assert len(border) == len(next_id) == len(set(next_id.values()))
    n = 0
    while next_id:
        n += 1
        u = first = next(iter(next_id))
        while True:
            u = next_id.pop(u)
            if u == first:
                break
    return n


def audit(root):
    meta = json.loads((root / "metrics.json").read_text())
    traces = json.loads((root / "traces.json").read_text())
    with np.load(root / "states.npz") as data:
        case = data["case"].item()
        v, f, b, bf = (
            data[k] for k in ("positions", "faces", "body_positions", "body_faces")
        )
        n = len(v)
        assert n == meta["frames"] == len(b) == len(meta["per_frame"])
        assert case == meta["case"]
        assert np.isfinite(v).all() and np.isfinite(b).all()
        assert all(
            len(t["values"]) == n and np.isfinite(t["values"]).all() for t in traces
        )
        assert str(data["checkpoint_sha256"]) == meta["checkpoint_sha256"]
        assert meta["fps"] == data["fps"] == 24 and 1 <= n <= 192
        assert meta["status"] == ("complete" if n == 192 else "smoke")
        assert np.allclose(data["times"], np.arange(n) / 24.0)
        warmup = 42 if case == "trousers" else 0
        stride = round(1.0 / (24 * meta["physics"]["dt"]))
        assert np.array_equal(data["saved_steps"], (np.arange(n) + warmup) * stride)
        assert np.allclose(
            (data["saved_steps"] - warmup * stride) * meta["physics"]["dt"],
            data["times"],
        )
        asset = pattern(case)
        for key, value in asset.items():
            assert np.allclose(data[key], value)
        base, triangles = collider(case)
        assert np.array_equal(bf, triangles)
        masks = data["pin_mask"]
        active = None
        for frame in range(n):
            assert np.allclose(b[frame], base + motion(case, frame / 24.0), atol=1e-6)
            name = phase(case, max(0, frame - 1))
            if active != name:
                active = name
                ids, _ = grasp(name, asset["tags"], v[max(0, frame - 1)])
            assert np.array_equal(np.flatnonzero(masks[frame]), ids)
            assert meta["per_frame"][frame]["phase"] == name
        assert data["saved_steps"][-1] == meta["steps"]
        assert [r["pins"] for r in meta["per_frame"]] == data["pin_mask"].sum(
            axis=1
        ).tolist()
    f = f.tolist()
    bf = bf.tolist()
    assert boundary_count(f) == (3 if case == "trousers" else 4)
    assert boundary_count(bf) == 0
    refs = list(map(set, f))
    tests = []
    for frame in range(n):
        cloth = BVHTree.FromPolygons(v[frame].tolist(), f, all_triangles=True)
        rigid = BVHTree.FromPolygons(b[frame].tolist(), bf, all_triangles=True)
        hits = len(cloth.overlap(rigid))
        pairs = sum(
            a < c and refs[a].isdisjoint(refs[c]) for a, c in cloth.overlap(cloth)
        )
        tests.append((hits, pairs))
    r = np.array(tests)
    result = dict(
        run=str(root),
        case=case,
        frames=n,
        steps=meta["steps"],
        min_vertex_gap_mm=meta["min_gap_mm"],
        peak_edge_ratio=meta["peak_edge_ratio"],
        body_overlap_frames=np.where(r[:, 0])[0].tolist(),
        self_overlap_frames=np.where(r[:, 1])[0].tolist(),
        max_body_pairs=int(max(r[:, 0])),
        max_self_pairs=int(max(r[:, 1])),
    )
    print(json.dumps(result), flush=True)
    return not r.any() and meta["min_gap_mm"] > 0


if __name__ == "__main__":
    runs = sys.argv[sys.argv.index("--") + 1 :]
    if not runs or not all([audit(Path(p)) for p in runs]):
        raise RuntimeError("Review the reported raw triangle overlaps or gaps.")

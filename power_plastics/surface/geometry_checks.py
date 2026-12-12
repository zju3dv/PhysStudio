"""Checks on exported triangles independent of the cell integrator."""
import json
import numpy as np
from .geometry import build


def audit(x, v, planes=(), **kwargs):
    x, v = np.asarray(x, dtype=float), np.asarray(v, dtype=float)
    tri, tag, info = build(x, v, planes, **kwargs)
    i, j = info["owner"], info["neighbor"]
    stats = info["metrics"]
    n = len(x)
    assert tri.dtype == np.float32 and tag.dtype == np.int32
    assert np.array_equal(j < 0, tag)
    assert np.all(i[j >= 0] < j[j >= 0])
    represented = np.zeros(n)
    area = np.zeros(3)
    closure = np.zeros((n, 3))
    max_power_error = 0.0
    for s in range(0, len(i), 100000):
        t = tri[s : s + 100000].astype(float)
        p = i[s : s + 100000]
        q = j[s : s + 100000]
        shared = q >= 0
        a, b, c = t.transpose(1, 0, 2)
        av = np.cross(b - a, c - a) * 0.5
        for axis in range(3):
            closure[:, axis] += np.bincount(p, av[:, axis], n)
            closure[:, axis] -= np.bincount(q[shared], av[shared, axis], n)
        area += np.bincount(np.minimum(q, 0) + 2, np.linalg.norm(av, axis=1), 3)
        represented += np.bincount(p, np.sum((a - x[p]) * av, axis=1) / 3, n)
        represented -= np.bincount(
            q[shared], np.sum((a[shared] - x[q[shared]]) * av[shared], axis=1) / 3, n
        )
        if np.any(shared):

            def power(site):
                return (
                    np.sum((t[shared] - x[site, None]) ** 2, axis=2) - info["weights"][site, None]
                )

            mismatch = np.abs(power(p[shared]) - power(q[shared]))
            max_power_error = max(max_power_error, float(mismatch.max()))
        for nx, ny, nz, h in planes:
            assert np.max(a @ np.array([nx, ny, nz])) <= h + 1e-5
    stats.update(
        export_error_max=float(np.max(np.abs(represented / v - 1))),
        closure_error_max=float(np.max(np.linalg.norm(closure, axis=1))),
        power_error_max=max_power_error,
        wall_area=area[0],
        air_area=area[1],
        internal_area=area[2],
    )
    print(json.dumps(stats), flush=True)
    assert stats["closure_error_max"] < 1e-5
    assert stats["power_error_max"] < 2e-5
    assert stats["export_error_max"] < 1.5e-4
    return tri, tag, info


if __name__ == "__main__":
    audit([[0, 0, 0]], [1])
    tri, tag, info = audit([[-0.4, 0, 0], [0.4, 0, 0]], [1, 1], tolerance=1.0e-8)
    assert np.max(np.abs(tri[tag == 0, :, 0])) < 1.0e-4
    rng = np.random.default_rng(33)
    x = np.indices((5, 6, 7)).reshape(3, -1).T + rng.uniform(-0.12, 0.12, (210, 3))
    v = rng.uniform(0.71, 1.28, len(x))
    tri, tag, data = audit(x, v)
    off = np.array([2.0, 3.5, -6.0])
    other, other_tag, other_data = audit(x + off, v)
    assert np.array_equal(tag, other_tag)
    assert np.array_equal(data["neighbor"], other_data["neighbor"])
    assert np.max(np.abs(tri + off - other)) < 2.0e-6
    audit(x, v, [[0, -1, 0, 0.18], [1, 0, 0, 4.35]])
    lattice = np.indices((5, 5, 5)).reshape(3, -1).T
    audit(lattice, np.ones(len(lattice)))

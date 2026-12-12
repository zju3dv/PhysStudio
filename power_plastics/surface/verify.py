"""Recover signed volumes and closure from both sides of each saved film."""
import json
import numpy as np


def check(directory, index, v0, foam, cfg):
    name = f"{index:04d}"
    metrics = json.loads((directory / (name + ".json")).read_text())
    src = directory.parent / "simulation" / "frames" / (name + ".npz")
    with np.load(src) as sim:
        x, jac = sim["x"], sim["J"]
    v = v0[: len(x)] * jac
    mask = foam[: len(x)]
    with np.load(directory / (name + ".npz")) as mesh:
        t, i, j = mesh["tri"], mesh["owner"], mesh["neighbor"]
    assert t.shape == (metrics["triangles"], 3, 3)
    assert t.dtype == np.float32 and i.dtype == j.dtype == np.int32
    assert np.isfinite(t).all() and (i >= 0).all() and (j >= -2).all()
    assert len(i) == len(j) == len(t)
    n = len(x)
    assert (i < n).all() and (j < n).all()
    assert np.all(foam[i]) and np.all(foam[j[j >= 0]])
    assert np.all(i[j >= 0] < j[j >= 0])
    recovered = np.zeros(n)
    boundary = np.zeros((n, 3))
    zero_area = 0
    wall_violation = 0.0
    above_rim = 0.0
    for first in range(0, len(i), 65536):
        idx = slice(first, first + 65536)
        a, b, c = t[idx].astype(float).transpose(1, 0, 2)
        p, q = i[idx], j[idx]
        inside = q >= 0
        av = np.cross(b - a, c - a) * 0.5
        if cfg["config"]["id"] == 0:
            contacts = (q == -2) & (np.maximum.reduce((a[:, 1], b[:, 1], c[:, 1])) > 13.0)
            above_rim += np.linalg.norm(av[contacts], axis=1).sum()
            if "rim" in cfg["options"]:
                below = t[idx][t[idx, :, 1] < cfg["options"]["rim"]]
                # Analytic support function for the six regular hexagon normals.
                x_abs = np.abs(below[:, 0].astype(float))
                z_abs = np.abs(below[:, 2].astype(float))
                support = np.maximum(x_abs, 0.5 * x_abs + 0.8660254037844386 * z_abs)
                wall_violation = max(
                    wall_violation, float(support.max(initial=0.0) - cfg["options"]["apothem"])
                )
        zero_area += int(np.sum(np.einsum("ij,ij->i", av, av) == 0))
        first_volume = np.einsum("ij,ij->i", a - x[p], av) / 3.0
        second_volume = np.einsum("ij,ij->i", a[inside] - x[q[inside]], av[inside]) / 3.0
        recovered += np.bincount(p, first_volume, n)
        recovered -= np.bincount(q[inside], second_volume, n)
        for axis in range(3):
            boundary[:, axis] += np.bincount(p, av[:, axis], n)
            boundary[:, axis] -= np.bincount(q[inside], av[inside, axis], n)
        for nx, ny, nz, h in cfg["options"]["planes"]:
            values = t[idx] @ np.array([nx, ny, nz])
            wall_violation = max(wall_violation, float(values.max() - h))
    errors = np.abs(recovered[mask] / v[mask] - 1.0)
    closure = np.linalg.norm(boundary[mask], axis=1)
    record = dict(
        frame=index,
        triangles=len(i),
        max_relative_error=float(errors.max()),
        max_closure_error=float(closure.max()),
        zero_area=zero_area,
        wall_violation=wall_violation,
        wall_area_touching_above_rim=float(above_rim),
        internal_area_fraction=metrics["internal_area"]
        / sum(metrics[k + "_area"] for k in ("internal", "wall", "air")),
    )
    return record

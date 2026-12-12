"""Reconstruct, reload and verify the films and liquid surfaces of one shot."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..records import digest, settings, write
from . import geometry, geometry_rim, liquid_checks, verify, water


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def films(points, volumes, foam, scene, planes, threads):
    if scene == 0:
        tri, owner, other, stats = geometry_rim.build(points, volumes, threads)
    else:
        tri, _, data = geometry.build(
            points[foam],
            volumes[foam],
            planes,
            threads,
            air_samples=48,
            air_radius=1.4,
            tolerance=1e-4,
        )
        ids = np.flatnonzero(foam).astype(np.int32)
        owner = ids[data["owner"]]
        other = data["neighbor"]
        inside = other >= 0
        other[inside] = ids[other[inside]]
        stats = data["metrics"]
    # Float32 serialization can collapse a sliver to a line. Remove only
    # these zero-area faces, then check oriented volumes on the saved mesh.
    keep = np.empty(len(tri), dtype=bool)
    areas = np.zeros(3)
    for start in range(0, len(tri), 65536):
        part = slice(start, start + 65536)
        a, b, c = tri[part].astype(float).transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        keep[part] = area > 0
        areas += np.bincount(2 + np.minimum(other[part], 0), area, minlength=3)
    stats.update(
        triangles=int(keep.sum()),
        collapsed_removed=int((~keep).sum()),
        wall_area=areas[0],
        air_area=areas[1],
        internal_area=areas[2],
    )
    return dict(tri=tri[keep], owner=owner[keep], neighbor=other[keep]), stats


def run(root, cfg, workers):
    src, dst, liquid = root / "simulation", root / "foam", root / "water"
    dst.mkdir(exist_ok=True)
    scene = cfg["id"]
    planes = [[0.0, -1.0, 0.0, 5.0 if scene == 2 else 0.0]]
    options = dict(planes=planes, air_samples=48, air_radius=1.4, tolerance=1e-4)
    if scene == 0:
        options.update(rim=13.0, apothem=12.0)
    if scene == 1:
        liquid.mkdir(exist_ok=True)
        options.update(spacing=0.385, step=0.115)
    folder = Path(__file__).parent
    sources = {p.name: digest(p) for p in folder.iterdir() if p.suffix in (".py", ".cpp")}
    meta = dict(config=cfg, options=options, source=digest(root / "audit.json"), code=sources)
    settings(dst / "config.json", meta)
    with np.load(src / "initial.npz") as data:
        v0, foam = data["V"], data["rho"] < 2

    def particles(i):
        with np.load(src / "frames" / f"{i:04d}.npz") as data:
            x = data["x"]
            return x, v0[: len(x)] * data["J"], foam[: len(x)]

    def export_water(i):
        path = liquid / f"{i:04d}.npz"
        x, v, f = particles(i)
        if not path.exists():
            tri, normals = water.build(
                x[~f], v[~f], spacing=options["spacing"], step=options["step"]
            )
            save(path, tri=tri, normals=normals)
        with np.load(path) as data:
            tri, normals = data["tri"], data["normals"]
        check = liquid_checks.audit(tri, normals, v[~f].sum(dtype=float))
        check.update(liquid_checks.profile(tri, 8.2, 12.55))
        if (
            any(
                check[k]
                for k in (
                    "open_edges",
                    "nonmanifold_edges",
                    "winding_errors",
                    "zero_area",
                    "axis_gap",
                )
            )
            or abs(check["relative_error"]) >= 0.001
            or check["normal_error"] >= 1e-5
        ):
            raise ValueError(f"Liquid mesh {i} failed validation: {check}")
        check.update(frame=i, sha256=digest(path))
        write(path.with_suffix(".json"), check)
        return check

    indices = range(cfg["frames"])
    reports = []
    for i in indices:
        path = dst / f"{i:04d}.npz"
        record = path.with_suffix(".json")
        if not (path.exists() and record.exists()):
            arrays, metrics = films(*particles(i), scene, planes, workers)
            save(path, **arrays)
            del arrays
            write(record, dict(metrics, frame=i))
        result = verify.check(dst, i, v0, foam, meta)
        if (
            result["max_relative_error"] >= 1.2e-4
            or result["max_closure_error"] >= 2e-5
            or result["wall_violation"] >= 2e-6
            or result["zero_area"]
            or result["wall_area_touching_above_rim"] > 0
        ):
            raise ValueError(f"Foam mesh {i} failed validation: {result}")
        reports.append(dict(result, sha256=digest(path)))
        print(
            "Foam",
            i,
            result["triangles"],
            "faces, max relative error",
            result["max_relative_error"],
            flush=True,
        )
    result = dict(foam=reports, source=meta["source"], settings=digest(dst / "config.json"))
    if scene == 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result["water"] = list(pool.map(export_water, indices))
    write(root / "surfaces.json", result)

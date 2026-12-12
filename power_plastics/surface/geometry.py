"""Postprocess a saved foam frame into volume-constrained Laguerre facets."""

import ctypes as ct
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np


@functools.lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_suffix(".cpp")
    default = Path(".cache/power_plastics")
    out = Path(os.getenv("POWER_GEOMETRY_CACHE", default))
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    dest = out / f"geometry-{digest}.so"
    if not dest.exists():
        temp = dest.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                os.getenv("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-fopenmp",
                "-shared",
                str(source),
                "-o",
                str(temp),
            ],
            check=True,
        )
        os.replace(temp, dest)
    lib = ct.CDLL(str(dest))
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    lib.build_diagram.argtypes = [I, P, P, I, P, I, I, D, D, I, P, P, P, P]
    lib.build_diagram.restype = P
    lib.get_facets.argtypes = [P, P, P, P]
    lib.get_facets.restype = None
    lib.release_diagram.argtypes = [P]
    lib.release_diagram.restype = None
    return lib


def build(
    centers,
    volumes,
    planes=None,
    threads=8,
    *,
    air_samples=72,
    air_radius=1.18,
    tolerance=1.0e-4,
    max_iterations=40,
):
    """Return (triangles, tags, info) with one copy of each shared facet.

    The retained halfspace of each wall [nx,ny,nz,h] is dot(n,x) <= h.
    Triangles are wound outward from their owner. Tags are 0 on internal
    films and 1 on exposed faces. A nonnegative neighbor is a bubble,
    -1 denotes air, and -2 denotes solid contact. Use owner-relative radial
    shading normals on air triangles if desired. Positions stay planar.

    Air candidates follow a Fibonacci sphere of radius air_radius * R_i.
    Remove candidates covered by another such sphere or outside the walls.
    Diagram construction has no dependency on previous simulation frames.
    """
    start = time.monotonic()
    x = np.ascontiguousarray(centers, dtype=np.float64)
    v = np.ascontiguousarray(volumes, dtype=np.float64).reshape(-1)
    n = len(v)
    if x.shape != (n, 3) or not np.isfinite(x).all() or not np.isfinite(v).all() or np.any(v <= 0):
        raise ValueError("Expected finite Nx3 sites and N positive finite target volumes")
    if not (threads >= 1 and air_samples >= 8 and air_radius > 0 and tolerance > 0):
        raise ValueError("Invalid air sampling, thread count or solver tolerance")
    if n and len(np.unique(x, axis=0)) != n:
        raise ValueError("Power diagram sites must be distinct")
    walls = np.array([] if planes is None else planes, dtype=np.float64, order="C").reshape(-1, 4)
    if len(walls):
        lengths = np.linalg.norm(walls[:, :3], axis=1)
        if not np.isfinite(walls).all() or (lengths == 0).any():
            raise ValueError("Each wall needs a finite, nonzero normal and a finite offset")
        walls /= lengths[:, None]
    stats = np.zeros(4, dtype=np.int32)
    weights, actual = np.empty(n), np.empty(n)
    if n:
        lib = _library()
        msg = ct.create_string_buffer(256)
        obj = lib.build_diagram(
            n,
            x.ctypes.data,
            v.ctypes.data,
            len(walls),
            walls.ctypes.data,
            threads,
            air_samples,
            air_radius,
            tolerance,
            max_iterations,
            weights.ctypes.data,
            actual.ctypes.data,
            stats.ctypes.data,
            msg,
        )
        if not obj:
            raise RuntimeError(msg.value.decode())
    try:
        count, ghosts, steps, evaluations = map(int, stats)
        tri = np.empty((count, 3, 3), np.float32)
        owner, neighbor = np.empty(count, np.int32), np.empty(count, np.int32)
        if n:
            lib.get_facets(obj, tri.ctypes.data, owner.ctypes.data, neighbor.ctypes.data)
    finally:
        if n:
            lib.release_diagram(obj)
    tag = (neighbor < 0).astype(np.int32)
    error = np.abs(actual / v - 1) if n else np.zeros(1)
    metrics = dict(
        bubbles=n,
        air_sites=ghosts,
        newton_steps=steps,
        diagram_evaluations=evaluations,
        triangles=count,
        internal_triangles=int(np.sum(neighbor >= 0)),
        wall_triangles=int(np.sum(neighbor == -2)),
        air_triangles=int(np.sum(neighbor == -1)),
        max_relative_error=float(error.max()),
        p95_relative_error=float(np.quantile(error, 0.95)),
        mean_relative_error=float(error.mean()),
        target_volume=float(v.sum()),
        volume=float(actual.sum()),
        seconds=time.monotonic() - start,
    )
    return (
        tri,
        tag,
        dict(metrics=metrics, owner=owner, neighbor=neighbor, weights=weights, volumes=actual),
    )

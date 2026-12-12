"""Finite-wall reconstruction of the falling-letter sequence."""
import ctypes as ct
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np


@functools.lru_cache()
def library():
    source = Path(__file__).with_suffix(".cpp")
    out = Path(os.getenv("POWER_GEOMETRY_CACHE", Path(".cache/power_plastics")))
    out.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        source.read_bytes() + source.with_name("geometry.cpp").read_bytes()
    ).hexdigest()[:16]
    dest = out / f"geometry_rim-{key}.so"
    if not dest.exists():
        temp = dest.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                os.getenv("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "-fopenmp",
                str(source),
                "-o",
                str(temp),
            ],
            check=True,
        )
        temp.replace(dest)
    lib = ct.CDLL(str(dest))
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    lib.tank_build.argtypes = [I, P, P, P, I, I, D, D, P, P, P]
    lib.tank_build.restype = P
    lib.get_facets.argtypes = [P, P, P, P]
    lib.get_facets.restype = None
    lib.tank_release.argtypes = [P]
    lib.tank_release.restype = None
    return lib


def build(centers, volumes, threads=6, samples=48, radius=1.4, tolerance=1.0e-4):
    start = time.monotonic()
    x = np.ascontiguousarray(centers, dtype=float)
    v = np.ascontiguousarray(volumes, dtype=float)
    if not (
        len(v) > 0
        and v.ndim == 1
        and x.shape == (len(v), 3)
        and np.all(np.isfinite(x))
        and np.all(np.isfinite(v))
        and np.all(v > 0)
        and threads > 0
    ):
        raise ValueError("Expected finite, positive volume data and one XYZ per site")
    walls = np.array(
        [[0.0, -1.0, 0.0, 0.0]]
        + [[np.cos(a), 0.0, np.sin(a), 12.0] for a in np.arange(6) * np.pi / 3]
    )
    walls /= np.linalg.norm(walls[:, :3], axis=1)[:, None]
    stats = np.zeros(4, dtype=np.int32)
    actual = np.empty_like(v)
    msg = ct.create_string_buffer(256)
    lib = library()
    d = lib.tank_build(
        len(x),
        x.ctypes.data,
        v.ctypes.data,
        walls.ctypes.data,
        threads,
        samples,
        radius,
        tolerance,
        actual.ctypes.data,
        stats.ctypes.data,
        msg,
    )
    if not d:
        raise RuntimeError(msg.value.decode())
    try:
        count, ghosts, steps, evaluations = map(int, stats)
        tri = np.empty((count, 3, 3), np.float32)
        owner, neighbor = np.empty(count, np.int32), np.empty(count, np.int32)
        lib.get_facets(d, tri.ctypes.data, owner.ctypes.data, neighbor.ctypes.data)
    finally:
        lib.tank_release(d)
    err = np.abs(actual / v - 1.0)
    metrics = dict(
        bubbles=len(x),
        air_sites=ghosts,
        newton_steps=steps,
        diagram_evaluations=evaluations,
        triangles=count,
        internal_triangles=int(np.sum(neighbor >= 0)),
        wall_triangles=int(np.sum(neighbor == -2)),
        air_triangles=int(np.sum(neighbor == -1)),
        target_volume=float(v.sum()),
        volume=float(actual.sum()),
        max_relative_error=float(err.max()),
        p95_relative_error=float(np.quantile(err, 0.95)),
        mean_relative_error=float(err.mean()),
        threads=threads,
        seconds=time.monotonic() - start,
    )
    return tri, owner, neighbor, metrics

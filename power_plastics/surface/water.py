"""Anisotropic density surface for simulated liquid sites, in world coordinates.

The postprocess reconstructs one free surface from all liquid sites. This is
an adaptation for imaging, independent of the solver's transfer kernels.
The CPU code is built once per source revision and requires a C++17 compiler.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _library():
    src = Path(__file__).with_suffix(".cpp").resolve()
    cache = Path(os.environ.get("POWER_PLASTICS_CACHE", Path(".cache/power_plastics")))
    cache.mkdir(exist_ok=True, parents=True)
    target = cache / ("water_" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            lib = Path(directory) / "water.so"
            subprocess.run(
                [
                    os.environ.get("CXX", "g++"),
                    "-std=c++17",
                    "-O3",
                    "-ffast-math",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            lib.replace(target)
    dll = ct.CDLL(str(target))
    array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    grid = [ct.c_int] * 3 + [ct.c_float, array]
    dll.density.argtypes = [ct.c_int, array, array] + grid
    dll.density.restype = None
    dll.contour.argtypes = grid + [ct.c_float, ct.c_double, ct.POINTER(ct.c_int)]
    dll.contour.restype = ct.c_void_p
    dll.export_mesh.argtypes = [ct.c_void_p, array, array]
    dll.export_mesh.restype = None
    return dll


def build(centers, volumes, *, spacing=None, step=None):
    """Return outward triangles and unit normals as two float32 (F,3,3) arrays.

    Supply active liquid centers (N,3) and their *current* volumes (N,).
    Use the same nominal spacing and absolute grid step across the shot to
    keep the sampling lattice fixed. The defaults infer spacing from volume
    and sample at three grid intervals per particle spacing.
    """
    p = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    v = np.broadcast_to(np.asarray(volumes, dtype=np.float64).reshape(-1), (len(p),))
    if not len(p):
        return np.empty((0, 3, 3), "f"), np.empty((0, 3, 3), "f")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(v)) and np.all(v > 0)):
        raise ValueError("Supply finite sites and positive liquid volumes")
    spacing = float(spacing if spacing is not None else np.cbrt(np.median(v)))
    step = float(step if step is not None else spacing / 3)
    if not (np.isfinite(step) and step > 0 and np.isfinite(spacing) and spacing > 0):
        raise ValueError("Spacing and step must be finite and positive")
    padding = 5 * spacing + 3 * step
    origin = np.floor((p.min(axis=0) - padding) / step) * step
    shape = np.ceil((p.max(axis=0) + padding - origin) / step).astype(int) + 1
    if np.prod(shape.astype(float)) > 256_000_000:
        raise ValueError(f"Grid {tuple(shape)} too large. Increase step or inspect for outliers.")
    points = np.ascontiguousarray((p - origin) / spacing, dtype="f")
    weights = np.ascontiguousarray(v / spacing**3, dtype="f")
    field = np.zeros(shape, dtype="f")
    grid = (*shape, step / spacing, field)
    lib = _library()
    lib.density(len(p), points, weights, *grid)
    volume = v.sum() / spacing**3
    count = min(field.size - 1, max(1, round(v.sum() / step**3)))
    level = np.partition(field.ravel(), -count)[-count]
    if level <= 0:
        raise ValueError("Water density is under-resolved. Try a smaller grid step.")
    size = ct.c_int()
    mesh = lib.contour(*grid, level, volume, ct.byref(size))
    tri = np.empty((size.value, 3, 3), "f")
    normals = np.empty_like(tri)
    lib.export_mesh(mesh, tri, normals)
    tri *= spacing
    tri += origin
    return tri, normals

"""Li et al. Dynamic Duo, Eq. 8 implicit FEM / MPM solve, SI units.

The shared library is built once per source hash in the project cache.
Requires a C++17 compiler and Eigen3 headers. No Python extension ABI.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np


@lru_cache(maxsize=1)
def _kernel(multi=False):
    code = Path(__file__).with_name("fem_ipc.cpp")
    cache = Path(os.environ.get("DUO_CACHE", Path.cwd() / ".cache" / "dynamic_duo")).expanduser().resolve()
    cache.mkdir(exist_ok=True, parents=True)
    args = [os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-march=native",
            "-fPIC", "-shared", "-DEIGEN_DONT_PARALLELIZE", "-DNDEBUG",
            "-I" + os.environ.get("EIGEN3_INCLUDE_DIR", "/usr/include/eigen3")]
    cpu = next((line for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("flags")), "") if Path("/proc/cpuinfo").exists() else ""
    source = code.read_bytes()
    use_gpu = not multi and os.environ.get("DUO_CUDA_PCG")=="1"
    if use_gpu:
        cuda_src = code.with_name('pcg.cu')
        cuda_home = Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))
        arch = os.environ.get("DUO_ARCH","sm_86")
        args.append('-DDUO_CUDA_PCG')
        source+=cuda_src.read_bytes()+repr((arch,cuda_home)).encode()
    if multi:
        args.append("-DDUO_MULTI")
        source += code.with_name("fem_multi.cpp").read_bytes()
    key = hashlib.sha256(source + repr((args, cpu)).encode()).hexdigest()[:16]
    path = cache / f"fem_{key}.so"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        ld=[]
        if use_gpu:
            obj=path.with_suffix(f".{os.getpid()}.o")
            subprocess.run([str(cuda_home/'bin/nvcc'),"-std=c++17","-O3","-arch="+arch,
                            "-Xcompiler","-fPIC","-c",str(cuda_src),"-o",str(obj)],check=True)
            ld=[str(obj),"-L"+str(cuda_home/'lib64'),"-Wl,-rpath,"+str(cuda_home/'lib64'),"-lcudart"]
        subprocess.run(args + [str(code), "-o", str(tmp)]+ld, check=True)
        os.replace(tmp, path)
    run = ct.CDLL(str(path)).fem_run
    run.argtypes = [ct.c_void_p] * 4
    run.restype = ct.c_int
    return run


def _points(a, size=None):
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or (size is not None and len(a) != size):
        raise ValueError("Expected points of shape (N, 3)")
    if not np.isfinite(a).all():
        raise ValueError("Non-finite positions, velocities or loads")
    return a


class FEM:
    """Triangular shell or single affine body with frictional IPC contact.

    density is kg/m², stretch N/m, bend N m, radius and dhat m, kappa N/m.
    mu is a scalar or one friction coefficient per triangle. Positive self_dhat activates shell
    self-contact within that distance, with friction self_mu. Prescribe fixed vertices with the mutable pinned mask.
    Use rigid=True for 12 affine DOFs, with rigidity energy in J controlled
    by rigid_k. The optional floor is a frictionless unilateral constraint.
    """
    def __init__(self, rest, faces, pinned=None, *, density=.3, stretch=300.,
                 bend=1e-4, radius, dhat=None, kappa=None, mu=0.,
                 gravity=(0., 0., -9.81), damping=0., tol=1e-2, max_iter=40,
                 rigid=False, rigid_k=1e5, floor_z=None, epsv=.01,
                 self_dhat=0., self_mu=.1):
        self.rest = _points(rest).copy()
        self.faces = np.ascontiguousarray(faces, dtype=np.int32)
        if (self.faces.ndim != 2 or self.faces.shape[1] != 3 or
            not len(self.faces) or self.faces.min() < 0 or self.faces.max() >= len(rest)):
            raise ValueError("Invalid triangle connectivity")
        self.x = self.rest.copy()
        self.v = np.zeros_like(self.x)
        self.contact = np.zeros_like(self.x)
        self.pinned = np.zeros(len(self.x), bool)
        if pinned is not None:
            self.pinned[np.asarray(pinned)] = True
        self.radius = float(radius)
        self.dhat = .25 * radius if dhat is None else float(dhat)
        self.kappa = kappa
        self.density, self.stretch, self.bend = density, stretch, bend
        self.tol, self.max_iter = tol, int(max_iter)
        self.epsv = epsv
        self.self_dhat = self_dhat
        self.self_mu = self_mu
        self.gravity = np.asarray(gravity, float).reshape(3)
        self.damping = damping
        self.mu = np.broadcast_to(np.asarray(mu, float), (len(faces),)).copy()
        self.floor_z = -np.inf if floor_z is None else float(floor_z)
        self.rigid, self.rigid_k = bool(rigid), float(rigid_k)
        a, b, c = self.rest[self.faces].transpose(1, 0, 2)
        areas = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        self.mass = np.bincount(self.faces.ravel(), np.repeat(areas * density / 3., 3),
                                minlength=len(self.x))
        if (min(self.mass) <= 0 or np.any(areas <= 0) or self.mu.min() < 0 or
                min(self.radius, self.dhat, self.epsv, self.tol, self.max_iter) <= 0 or
                (self.kappa is not None and self.kappa <= 0)):
            raise ValueError("Invalid FEM geometry or material parameters")
        self.rest_center = np.average(self.x, axis=0, weights=self.mass)
        self.com = self.rest_center.copy()
        self.A = np.eye(3)
        self.body = self.rest.copy()
        self.external_count = 0
        self._run = _kernel(multi=getattr(self, "_multibody", False))

    def step(self, px, pv, mass, h, nsub, xhat=None, *, loads=None, targets=None, body=None):
        """Run one coupling solve without advancing MPM.

        Supply unscaled physical particle mass (scalar), the FEM dt h and
        number of MPM substeps. Pass the previous returned xhat with the
        same particle ordering. Initialize newly emitted rows with px.
        Optional loads [V,3] are nodal forces in N. targets [V,3] specifies
        pinned vertex positions. body [V,3] updates local affine geometry,
        e.g. rotating blades. Returns (normal force, friction force, basis
        velocity, xhat, diagnostics). xhat is double precision to preserve
        feasibility. Only forces and basis velocities are cast to float32.
        """
        if h <= 0 or mass <= 0 or nsub < 1:
            raise ValueError("Positive timestep, particle mass and substep count required")
        px = _points(px)
        pv = _points(pv, len(px))
        xhat = px if xhat is None else _points(xhat, len(px))
        mp = mass * (2 * nsub) / (nsub + 1)
        arrays, stats, state = self._call(px, pv, xhat, h, mp, loads, targets, body, 0)
        self.x, self.v = arrays[7:9]
        self.contact = arrays[13]
        self.body = arrays[1].copy()
        self.A = state[1:].T.copy()
        self.com = state[0].copy() if self.rigid else np.average(self.x, axis=0, weights=self.mass)
        names = ("candidates", "contacts", "newton", "cg", "particle_iters", "ccd_cuts",
                 "fem_residual", "particle_residual", "min_gap", "force_balance", "momentum_error")
        info = {k: (int(v) if j < 6 else float(v)) for j, (k, v) in enumerate(zip(names, stats))}
        if self.self_dhat:
            info.update(self_contacts=int(stats[11]), self_min_gap=float(stats[12]),
                        self_candidates=int(stats[13]))
        info["converged"] = bool(stats[6] < self.tol and stats[7] < self.tol)
        return (*(a.astype(np.float32) for a in arrays[9:12]), arrays[12], info)

    def external(self, px, xhat):
        """Rendering-only state. Never feed this array to the next time step."""
        px = _points(px)
        arrays, stats, _ = self._call(px, np.zeros_like(px), _points(xhat, len(px)),
                                      1., 1., None, None, None, 1)
        self.external_count = int(stats[0])
        return arrays[12].astype(np.float32)

    def _call(self, px, pv, xhat, h, mp, loads, targets, body, mode):
        n = len(self.rest)
        if self.rigid and self.pinned.any():
            raise ValueError("Cannot pin individual vertices of an affine body")
        size = np.array([n, len(self.faces), len(px), self.max_iter, self.rigid, mode], np.int32)
        k = self.kappa if self.kappa is not None else .4 * mp / h**2
        par = np.array([h, self.radius, self.dhat, k, self.epsv, self.tol, self.rigid_k,
                        mp, *self.gravity, *self.rest_center, self.density, self.stretch,
                        self.bend, self.damping, self.floor_z,
                        self.self_dhat, self.self_mu], np.float64)
        state = np.vstack((self.com, self.A.T)).astype(np.float64, order="C")
        stats = np.zeros(16)
        arrays = [self.rest, _points(body if body is not None else self.body, n),
                  _points(loads, n) if loads is not None else np.zeros_like(self.rest),
                  _points(targets if targets is not None else self.x, n), px, pv, xhat,
                  _points(self.x, n).copy(), _points(self.v, n).copy(),
                  *(np.empty_like(px) for _ in range(4)), np.zeros_like(self.rest),
                  np.ascontiguousarray(self.pinned, np.int32), stats, self.faces,
                  np.ascontiguousarray(np.broadcast_to(self.mu, (len(self.faces),)), np.float64), state]
        if getattr(self, "_multibody", False):
            arrays.extend(self._bearing_args())
        ptr = (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
        msg = ct.create_string_buffer(256)
        if self._run(size.ctypes.data, par.ctypes.data, ptr, msg):
            raise RuntimeError(msg.value.decode())
        return arrays, stats, state

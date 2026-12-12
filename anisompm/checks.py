"""Check stress, fracture driving force, damage history and the grid stencil."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import warp as wp

from . import PRESETS
from .model import Material, criterion, evolve, kirchhoff
from .mpm import Grid, laplacian
from .presets import load


@wp.kernel
def probe(
    F: wp.array(dtype=wp.mat33),
    props: wp.array(dtype=Material),
    tau: wp.array(dtype=wp.mat33),
    result: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    m = props[i]
    tau[i] = kirchhoff(F[i], m, 0.6)
    phi = float(0.0)
    if m.sigc > 0.0:
        phi = criterion(F[i], m)
    d, h = evolve(0.3, 2.0, phi, 0.0, 0.15, 1.0, 1)
    result[i] = wp.vec3(phi, d, h)


@wp.kernel
def stencil(x: wp.array(dtype=wp.vec3), grid: Grid, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = laplacian(x[i], grid)


def energy(f, m, d, fibers):
    j = np.linalg.det(f)
    g = m.residual + (1 - m.residual) * (1 - d) ** 2
    value = 0.5 * m.lam * (j - 1) ** 2 * (g if j >= 1 else 1)
    if m.law:
        _, r = np.linalg.qr(f)
        r = np.sign(np.diag(r))[:, None] * r
        value += 0.5 * m.mu * g * np.sum((r - np.eye(3)) ** 2)
        if m.alpha1 < 0:
            value += 0.5 * m.mu * (1 - g) * (r[0, 0] - 1) ** 2
    else:
        value += m.mu * g * (0.5 * (np.sum(f * f) - 3) - (j - 1))
        if fibers:
            for col, k in enumerate((m.k1, m.k2)):
                value += 0.5 * k * (np.linalg.norm(f[:, col]) - 1) ** 2
    return value


def stress(f, m, d, fibers=True):
    # Differentiate along (I + epsilon E_ij) F to obtain the Kirchhoff stress.
    eps = 1e-6
    values = []
    for e in np.eye(9).reshape(9, 3, 3):
        h = eps * (e @ f)
        values.append((energy(f + h, m, d, fibers) - energy(f - h, m, d, fibers)) / (2 * eps))
    return np.reshape(values, (3, 3))


def driving_force(f, m):
    if m.sigc <= 0:
        return 0.0
    s = stress(f, m, 0, False) / np.linalg.det(f)
    lam, q = np.linalg.eigh((s + s.T) * 0.5)
    pos = (q * np.maximum(lam, 0)) @ q.T
    u, _, vt = np.linalg.svd(f)
    r = u @ vt
    a = r @ np.diag([1 + m.alpha1, 1 + m.alpha2, 1]) @ r.T
    return np.trace(a @ pos @ a @ pos) / m.sigc**2


def check():
    rng = np.random.default_rng(1729)
    states = [np.eye(3), 0.85 * np.eye(3), np.diag([1.47, 0.94, 0.91])]
    for _ in range(8):
        f = np.eye(3) + rng.normal(size=(3, 3)) * 0.14
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        states.extend((f, q @ f))
    fs, props = [], []
    for name, spec in PRESETS.items():
        for solid in load(name, spec["settings"]).materials:
            mat = Material()
            for k, v in solid.params(1.0).items():
                setattr(mat, k, v)
            props.extend([mat] * len(states))
            fs.extend(states)
    f = np.array(fs, dtype=np.float32)
    n = len(f)
    tau = wp.empty(n, dtype=wp.mat33)
    result = wp.empty(n, dtype=wp.vec3)
    wp.launch(
        probe, n, inputs=[wp.array(f, dtype=wp.mat33), wp.array(props, dtype=Material), tau, result]
    )
    ref = [(x.astype(float), m) for x, m in zip(f, props)]
    expected = np.array([stress(x, m, 0.6) for x, m in ref])
    phi = np.array([driving_force(x, m) for x, m in ref])
    pred, d, h = result.numpy().T
    h0 = np.maximum(2, phi - 1)
    d0 = np.minimum(1, 0.3 + 0.15 * (0.7 * h0 - 0.3))
    stress_error = np.max(
        np.linalg.norm(tau.numpy() - expected, axis=(1, 2)) / np.array([m.mu for m in props])
    )
    drive_error = np.max(np.abs(pred - phi) / np.maximum(1, phi))
    np.testing.assert_allclose(stress_error, 0, atol=1e-5)
    np.testing.assert_allclose(drive_error, 0, atol=2e-4)
    np.testing.assert_allclose(d, d0, rtol=2e-4)
    np.testing.assert_allclose(h, h0, rtol=2e-4)
    np.testing.assert_allclose(pred.reshape(-1, len(states))[:, :2], 0, atol=1e-6)
    grid = Grid()
    grid.nx = grid.ny = grid.nz = 10
    grid.idh = 1.0
    grid.offset = wp.vec3(0.0)
    xyz = wp.array(rng.uniform(2.0, 7.0, (64, 3)).astype("f"), dtype=wp.vec3)
    out = wp.empty(64, dtype=float)
    index = np.indices((10, 10, 10)) - 5
    errors = []
    for field, exact in ((np.ones((10, 10, 10)), 0), ((index**2).sum(axis=0), 6)):
        grid.damage = wp.array(field.ravel().astype("f"), dtype=float)
        wp.launch(stencil, 64, inputs=[xyz, grid, out])
        errors.append(float(np.max(np.abs(out.numpy() - exact))))
    np.testing.assert_allclose(errors, 0, atol=3e-5)
    return dict(
        states=n,
        stress_over_mu=float(stress_error),
        scaled_drive_error=float(drive_error),
        constant_laplacian_error=errors[0],
        quadratic_laplacian_error=errors[1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", default="0")
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("WARP_CACHE_PATH", str(a.output.resolve() / ".cache"))
    wp.init()
    wp.set_device("cuda:0")
    report = json.dumps(check(), indent=2)
    (a.output / "checks.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

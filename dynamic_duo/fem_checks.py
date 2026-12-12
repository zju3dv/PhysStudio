"""Numerical checks for the Dynamic Duo CPU coupling solve.

Run with python -m dynamic_duo.fem_checks
"""
import json
import numpy as np

from .fem import FEM


def gradient(fun, x, step=1.e-8):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        plus, minus = x.copy(), x.copy()
        plus[i] += step
        minus[i] -= step
        g[i] = (fun(plus) - fun(minus)) / (2 * step)
    return g


def angle(x):
    a, b, c, d = x
    e = b - a
    l, r = np.cross(e, c - a), np.cross(d - a, e)
    return np.arctan2(e @ np.cross(l, r), np.linalg.norm(e) * (l @ r))


def shell():
    # Unpinned hinge, nonzero rest curvature and a tilted, stretched start.
    rest = np.array([[0., 0., 0.], [.12, 0., 0.], [.02, .08, .01], [.04, -.1, .02]])
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    f = FEM(rest, faces, radius=.005, density=1., stretch=250., bend=.008,
            gravity=[0.] * 3, tol=1e-9, max_iter=100)
    f.x[2] += [.006, -.004, .023]
    f.x[3] += [-.002, .003, .009]
    f.v[1] = [.1, -.15, .2]
    h = .001
    x0, v0 = f.x.copy(), f.v.copy()
    empty = np.empty((0, 3))
    *_, s = f.step(empty, empty, .001, h, 10)
    assert s["converged"], s
    inv, areas = [], []
    for t in rest[faces]:
        ds = (t[1:] - t[0]).T
        inv.append(np.linalg.inv(np.linalg.qr(ds)[1]))
        areas.append(.5 * np.linalg.norm(np.cross(*ds.T)))
    kb = 3 * f.bend * np.linalg.norm(rest[0] - rest[1]) ** 2 / sum(areas)

    def energy(x):
        elastic = .5 * kb * (angle(x) - angle(rest)) ** 2
        for t, ref, area in zip(x[faces], inv, areas):
            sv = np.linalg.svd((t[1:] - t[0]).T @ ref, compute_uv=False)
            elastic += .5 * f.stretch * area * ((sv - 1.) ** 2).sum()
        return elastic

    inertial = (f.v - v0) * f.mass[:, None] / h
    fd = gradient(energy, f.x)
    err = np.linalg.norm(inertial + fd) / np.linalg.norm(inertial)
    momentum = np.linalg.norm(inertial.sum(0)) * h
    assert err < 1e-6 and momentum < 1e-10, (err, momentum)
    assert energy(f.x) < energy(x0)
    return dict(relative_gradient_error=err, momentum_error=momentum, newton=s["newton"])


def contact():
    # One particle over a free triangle. Center differences use signed
    # plane distance, independent of the solver's closest-feature code.
    rest = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]])
    f = FEM(rest, [[0, 1, 2]], radius=.005, density=2., stretch=100., bend=0.,
            kappa=80., mu=.35, gravity=[0.] * 3, tol=2e-8, max_iter=100)
    p = np.array([[.02, .03, .00585]])
    v = np.array([[.4, -.1, -.25]])
    dt, mass, n = .002, .0002, 20
    fn, ft, vb, hat, s = f.step(p, v, mass, dt, n)
    assert s["converged"], s

    def barrier(g):
        return -f.kappa * (g - f.dhat) ** 2 * np.log(g / f.dhat)

    gap0 = p[0, 2] - f.radius
    lam = (barrier(gap0 - 1e-9) - barrier(gap0 + 1e-9)) / 2e-9
    w = np.array([.5, .2, .3])
    assert np.allclose(vb[0], w @ f.v, atol=1.e-8)

    def potential(y):
        a, b, c, q = y
        normal = np.cross(b - a, c - a)
        gap = normal @ (q - a) / np.linalg.norm(normal) - f.radius
        slip = q - p[0] - w @ (y[:3] - rest)
        u, eps = np.linalg.norm(slip[:2]), dt * f.epsv
        friction = u - eps / 3. if u > eps else u * u / eps * (1. - u / (3. * eps))
        return barrier(gap) + f.mu[0] * lam * friction

    numerical = gradient(potential, np.vstack((f.x, hat)), step=1e-9)
    applied = np.vstack((f.contact, fn + ft))
    err = np.linalg.norm(applied + numerical) / np.linalg.norm(applied)
    mp = mass * 2 * n / (n + 1)
    momentum = (f.v * f.mass[:, None]).sum(0) + mp * ((hat - p) / dt - v).sum(0)
    assert err < 1.e-6 and np.linalg.norm(momentum) < 1.e-9, (err, momentum)
    assert float(ft[0] @ v[0]) < 0 and s["force_balance"] < 1.e-12
    return dict(relative_gradient_error=err, momentum_error=np.linalg.norm(momentum),
                action_reaction=s["force_balance"], newton=s["newton"])


def tunneling():
    rest = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]])
    f = FEM(rest, [[0, 1, 2]], [0, 1, 2], radius=.005, gravity=[0.] * 3)
    p = np.array([[.03, .03, .02], [.03, .03, -.02], [-.003, .03, .02],
                  [-.002, -.002, -.02], [.2, .03, .02]])
    v = np.zeros_like(p)
    v[:, 2] = -2. * p[:, 2] / .002
    fn, _, _, hat, s = f.step(p, v, .0001, .002, 10)
    assert s["converged"], s
    end = p + v * .002
    # Here use the straight sweep from the initial feasible state. During
    # Newton optimization a particle can legitimately slide around an edge.
    view = f.external(end, p)
    assert f.external_count == 4 and np.allclose(view[-1], end[-1])
    assert np.all(hat[:2, 2] * p[:2, 2] > 0) and np.all(view[:-1, 2] * p[:-1, 2] > 0)
    assert np.all(fn[:2, 2] * p[:2, 2] > 0) and np.all(fn[-1] == 0)
    return dict(ccd_clipped=f.external_count, min_gap=s["min_gap"])


def affine():
    xyz = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .1, 0.], [0., 0., .1]])
    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    f = FEM(xyz, faces, radius=.005, rigid=True, density=10., rigid_k=1.e4,
            gravity=[0.] * 3, tol=1.e-8, max_iter=80)
    p = np.array([[.1, .02, -.006]])
    v = np.array([[0., 0., 1.]])
    body = xyz.copy()
    body[3, 1] += .0001
    fn, _, _, hat, s = f.step(p, v, .002, .002, 10, body=body)
    assert s["converged"] and fn[0, 2] < 0., s
    assert np.allclose(f.x, (body - f.rest_center) @ f.A.T + f.com, atol=1.e-12)
    assert s["momentum_error"] < 1.e-8
    return dict(orthogonality_error=np.linalg.norm(f.A.T @ f.A - np.eye(3)),
                momentum_error=s["momentum_error"], min_gap=s["min_gap"])


def tight_gap():
    # The near-rank-one barrier block must survive Schur elimination.
    rest = np.array([[0., 0., 0.], [.1, .02, .01], [0., .1, -.02]])
    f = FEM(rest, [[0, 1, 2]], radius=.005, density=1., gravity=[0.] * 3,
            tol=1.e-7, max_iter=100)
    n = np.cross(rest[1], rest[2])
    n /= np.linalg.norm(n)
    p = rest.mean(0) + n * (f.radius + 1.e-10)
    *_, s = f.step(p[None], -.001 * n[None], .001, .002, 10)
    assert s["converged"] and s["min_gap"] > 0, s
    return dict(min_gap=s["min_gap"], momentum_error=s["momentum_error"])


def self_contact():
    # Two transverse slender triangles. No vertex projects strictly inside the other
    # face. The closest features are the crossing edge interiors.
    rest = np.array([[-.04, 0., 0.], [.04, 0., 0.], [0., .015, 0.],
                     [0., -.04, .004], [0., .04, .004], [.015, 0., .004]])
    faces = [[0, 1, 2], [3, 4, 5]]
    empty = np.zeros((0, 3))
    f = FEM(rest, faces, radius=.004, density=.47, stretch=4000., gravity=[0.] * 3,
            self_dhat=.001, self_mu=.1, tol=1.e-4)
    f.v[3:, 2] = -3.
    v0 = f.v.copy()
    *_, s = f.step(empty, empty, .0001, .002, 100)
    assert s["converged"] and s["self_contacts"] and s["self_min_gap"] > 0., s
    # Evaluate signed separation where the first two edges cross in xy.
    a, b, _, c, d, _ = f.x
    u, v = np.linalg.solve(np.column_stack((b - a, c - d))[:2], (c - a)[:2])
    assert 0 < u < 1 and 0 < v < 1 and (c + v * (d - c))[2] > (a + u * (b - a))[2]
    residual = np.linalg.norm(((f.v - v0) * f.mass[:, None]).sum(0))
    assert residual < 1.e-8
    return dict(min_gap=s["self_min_gap"], momentum_error=residual, newton=s["newton"])


if __name__ == "__main__":
    print(json.dumps(dict(shell=shell(), contact=contact(), tunneling=tunneling(),
                          affine=affine(), tight_gap=tight_gap(),
                          self_contact=self_contact()), indent=2))

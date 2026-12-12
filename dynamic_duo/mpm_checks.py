"""Run with python -m dynamic_duo.mpm_checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from .mpm import MPM


def _fixture(device, name="water", capacity=8, gravity=(0, 0, 0), **kwargs):
    return MPM(name, capacity, .005, (-.1, -.1, 0), (.1, .1, .12),
               device=device, gravity=gravity, **kwargs)


def test_constant_load(device):
    s = _fixture(device)
    initial = np.array([[.013, -.021, .053], [.060, -.031, .061]])
    s.add(initial)
    h, n = .002, 40
    acceleration = np.array([0., 0., 10.])
    s.set_contact([s.mass * acceleration], indices=[1])
    s.advance(h, n)
    np.testing.assert_allclose(s.coupling_mass(n), 2 * n / (n + 1) * s.mass)
    np.testing.assert_allclose(s.x0.numpy()[:s.n], initial, atol=1e-8)
    np.testing.assert_allclose(s.v0.numpy()[:s.n], 0.)
    np.testing.assert_allclose(s.v.numpy()[0], 0.)
    np.testing.assert_allclose(s.v.numpy()[1], h * acceleration, atol=1e-6)
    displacement = h**2 * acceleration * (n + 1) / (2 * n)
    np.testing.assert_allclose(s.x.numpy()[1] - initial[1], displacement, atol=5e-8)
    s.set_contact()
    s.advance(h, n)
    np.testing.assert_allclose(s.v.numpy()[1], h * acceleration, atol=1e-6)
    return dict(velocity=s.v.numpy()[1].tolist(), predicted_displacement=displacement.tolist())


def test_friction(device):
    s = _fixture(device)
    s.add([[.0031, 0., .051], [.05, 0., .05]], [.5, 0., 0.])
    # Sliding and sticking on a moving plane. Keep the tangential direction
    # intentionally stale, so adding the force as a fixed vector fails.
    h = .002
    s.set_contact(np.tile([0., 0., 400. * s.mass], (2, 1)),
                  np.array([[0., 100., 0.], [0., 300., 0.]]) * s.mass,
                  np.tile([.2, 0., 0.], (2, 1)))
    s.advance(h, 40)
    v = s.v.numpy()[:s.n]
    np.testing.assert_allclose(v, [[.3, 0., .8], [.2, 0., .8]], atol=4e-6)
    return v.tolist()


def test_momentum(device):
    x = np.random.default_rng(34).uniform([-.02, -.02, .045], [.02, .02, .085], (512, 3))
    v = np.random.default_rng(12).normal(loc=[.05, -.2, .1], scale=.2, size=x.shape)
    s = _fixture(device, capacity=len(x))
    s.add(x, v)
    s.advance(.002, 40)
    error = float(np.linalg.norm(np.mean(s.v.numpy().astype(float) - v, axis=0)))
    assert error < 2e-6, error
    return dict(mean_velocity_error=error)


def test_inlet(device):
    s = _fixture(device, "honey", inlet_z=.06, inlet_speed=.4, gravity=(0, 0, -9.81))
    s.add([[0., 0., .08]])
    assert s.substeps(.002, 1.e-5) == 200
    s.advance(.002, 200)
    s.add([[0., .03, .08]])
    s.advance(.002, 200)
    np.testing.assert_allclose(s.v.numpy()[:s.n, 2], -.4, atol=1e-6)
    s.stop_inlet()
    s.advance(.002, 200)
    np.testing.assert_allclose(s.v.numpy()[:s.n, 2], -.41962, atol=2e-5)
    return dict(released_vz=s.v.numpy()[:s.n, 2].tolist())


def test_impact(device):
    x = (np.indices((16,) * 3).reshape(3, -1).T + .5) * .0025 + [-.02, -.02, .03]
    stats = {}
    for name, n in (("water", 40), ("sand", 100), ("honey", 200)):
        s = _fixture(device, name, capacity=len(x), gravity=(0, 0, -9.81), wall_friction=.4)
        s.add(x)
        assert s.substeps(.002) <= n
        for i in range(100):
            s.advance(.002, n)
            if i == 20:
                assert np.max(np.abs(s.J.numpy() - 1.)) < .001
        d = s.diagnostics()
        assert d["finite"] and d["inversions"] == d["escapes"] == 0
        assert .7 < d["min_J"] <= d["max_J"] < 1.4
        assert d["max_speed"] < 1.
        assert d["kinetic_energy"] < d["total_mass"] * 9.81 * .03
        d["width"] = float(np.ptp(s.x.numpy()[:, 0]))
        if name == "sand":
            e = np.log(np.linalg.svd(s.F.numpy().astype(float), compute_uv=False))
            dev_norm = np.linalg.norm(e - e.mean(axis=1, keepdims=True), axis=1)
            limit = -(1. + 1.5 * s._s.lam / s._s.mu) * s._s.alpha * e.sum(axis=1)
            d["max_yield_residual"] = float(np.max(dev_norm - limit))
            assert d["max_yield_residual"] < 1.e-5
        stats[name] = d
    assert stats["water"]["width"] > stats["sand"]["width"] > stats["honey"]["width"]
    return stats


def test_jet(device):
    """Check the actual scene's inlet before the first FEM interaction."""
    from scipy.sparse import coo_matrix, csgraph
    from scipy.spatial import cKDTree

    from .scenes import disk, finalize, initial, settings, source

    c = finalize(settings("honey"))
    h, spacing = c["h"], c["spacing"]
    positions, velocities, _ = initial(c)
    steps = round(.12 / h)
    added_layers = round(steps * h * c["speed"] / spacing)
    expected = len(positions) + added_layers * len(disk(c["stream_radius"], spacing))
    s = MPM("honey", expected, c["dx"], c["lower"], c["upper"], device=device,
            ppc=c["ppc"], density=c["density"], bulk=c["bulk"], viscosity=c["viscosity"],
            wall_friction=c["wall_friction"], inlet_z=c["height"] - .02, inlet_speed=c["speed"])
    s.add(positions, velocities)
    for step in range(steps):
        s.advance(h, c["substeps"])
        layer = source(c, step * h, (step + 1) * h)
        if layer is not None:
            s.add(layer, [0., 0., -c["speed"]])
    assert s.n == expected
    d = s.diagnostics()
    x = s.x.numpy()[:s.n]
    edges = cKDTree(x).query_pairs(1.6 * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(s.n,) * 2)
    d["components"] = int(csgraph.connected_components(graph, directed=False)[0])
    d["largest_vertical_gap"] = float(np.diff(np.sort(x[:, 2])).max())
    d["volume_ratio"] = d["volume"] / (s.n * s.volume)
    d["min_z"] = float(x[:, 2].min())
    assert d["finite"] and d["inversions"] == d["escapes"] == 0
    assert d["components"] == 1 and abs(d["volume_ratio"] - 1) < .005
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--quick", action="store_true", help="Skip the drop and streaming regressions")
    parser.add_argument("--output", type=Path, help="Optional new JSON file for the checks")
    args = parser.parse_args()
    checks = [test_constant_load, test_friction, test_momentum, test_inlet]
    if not args.quick:
        checks.extend((test_impact, test_jet))
    report = json.dumps({check.__name__: check(args.device) for check in checks}, indent=2)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            print(report, file=f)


if __name__ == "__main__":
    main()

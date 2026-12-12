"""Brute-force support, row/column capacity and serial XPBD checks."""
import argparse
import json
import numpy as np
import warp as wp
from .solver import Simulator, S, Y


def verify(ratio, power, floor=False):
    rng = np.random.default_rng(82)
    n = 48
    x = (rng.uniform(-1.0, 1.0, (n, 3)) + [0, 1.2 if floor else 19.0, 0]).astype("f")
    v = rng.normal(0.0, 0.025, x.shape).astype("f")
    vol = rng.uniform(0.09, 0.4, n).astype("f")
    rho = np.where(np.arange(n) % 2 == 0, 1.0, 1000.0 / 77.0).astype("f")
    cfg = dict(
        id=0,
        h=0.005,
        dt=0.001,
        E=100000.0,
        nu=0.3,
        bulk=57692.0,
        yield_stress=63.8,
        eta=54.0,
        exponent=1.0,
        iterations=2,
        sinkhorn=128,
        t_ratio=ratio,
        air_power=power,
    )
    model = Simulator(cfg, x, v, vol, rho)
    s = model.s
    s.gravity = 0.0
    model.step(n, np.zeros((2, 3)))
    result = dict(t_ratio=ratio, air_power=power, floor=floor)
    tc = s.nt.numpy()
    tids = s.tidx.numpy()
    kernel = s.kernel.numpy()
    toff = s.toff.numpy()
    trows = [np.arange(b, b + m) for b, m in zip(toff, tc)]
    t = np.concatenate(trows)
    p = np.repeat(np.arange(n), tc)
    grid, inv = np.unique(tids[t], return_inverse=True)
    shape = (ratio * S, ratio * Y, ratio * S)
    assert len(grid) == s.size.numpy()[3]
    assert np.array_equal(grid, np.sort(s.active.numpy()[: len(grid)]))
    # Independent Eq. 26–27 evaluation over a larger cube.
    eps = 2.0 * (vol.astype("d") / vol.min()) ** (2.0 / 3.0)
    dx = np.indices([19] * 3).reshape(3, -1).T - 9
    xyz = (x + [40.0, 8.0, 40.0]) * ratio
    max_gap = 0.0
    for i, row in enumerate(trows):
        ijk = dx + np.rint(xyz[i]).astype(int)
        d = np.sum((ijk - xyz[i]) ** 2, axis=1)
        indices = np.ravel_multi_index(ijk.T, shape)
        k = np.exp(-d / eps[i])
        ok = d <= 9.0 * eps[i]
        if not np.array_equal(indices[ok], tids[row]):
            edge = np.isin(indices, tids[row]) ^ ok
            assert np.max(abs(d[edge] / eps[i] - 9.0)) < 0.0002
            ok = np.isin(indices, tids[row])
        max_gap = max(max_gap, np.max(abs(k[ok] - kernel[row])))
    result["kernel_abs"] = float(max_gap)
    q = np.array(np.unravel_index(grid, shape)).T / ratio - [40.0, 8.0, 40.0]
    air = np.ones(len(grid))
    radii = (vol * 3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    np.minimum.at(air, inv, (np.linalg.norm(x[p] - q[inv], axis=1) / (2.0 * radii[p])) ** power)
    cap = np.clip(0.5 + ratio * q[:, 1], 0, 1) / ratio**3
    sj = s.sj.numpy()[grid].astype("d")
    T = s.scale.numpy()[p].astype("d") * kernel[t] * sj[inv]
    result["air_abs"] = float(np.max(np.abs(air - s.air.numpy()[grid])))
    result["column_max"] = float(np.max(np.abs(np.bincount(inv, T) + sj * cap * air - cap)) * ratio**3)
    result["row_max"] = float(np.max(abs(np.bincount(p, T) / vol - 1.0)))
    result["centroid_max"] = float(
        np.max(
            abs(
                np.stack([np.bincount(p, T * a[inv]) / vol for a in q.T], 1)
                - s.center.numpy()
                - s.base.numpy()
                + [40.0, 8.0, 40.0]
            )
        )
    )
    result["mass_rel"] = float(abs(s.mass.numpy().sum(dtype="d") / (vol * rho).sum(dtype="d") - 1.0))
    foam = rho < 2.0
    result["determinant_abs"] = float(abs(np.linalg.det(s.fe.numpy()[foam]) - s.J.numpy()[foam]).max())
    if not floor:
        result.update(serial_solve(model, vol, rho, v, cfg["iterations"]))
    for key, val in result.items():
        if key not in ("t_ratio", "air_power", "floor"):
            assert val < (5.0e-4 if key == "serial_grid_max" else 1.0e-4), result
    return result


def serial_solve(model, vol, rho, v, sweeps):
    """Execute the exact same particle order on CPU, one velocity write at a time."""
    s = model.s
    rows = [np.arange(b, b + m) for b, m in zip(s.soff.numpy(), s.ns.numpy())]
    nodes = s.sidx.numpy()
    deriv = s.deriv.numpy().astype("d")
    width = (int(s.size.numpy()[2]) + 1) // 3
    nx = (S + 4 * width - 1) // (4 * width) * 4
    ny = (Y + 4 * width - 1) // (4 * width) * 4
    heads = s.tile.numpy()[: nx * ny * nx].reshape(nx, ny, nx)
    link = s.link.numpy()
    visited = []
    for i, j, k in np.ndindex(4, 4, 4):
        occupied = set()
        tiles = heads[i::4, j::4, k::4]
        for p in tiles[tiles >= 0]:
            current = set()
            while p >= 0:
                current.update(nodes[rows[p]])
                visited.append(p)
                p = link[p]
            assert not current.intersection(occupied)
            occupied.update(current)
    assert sorted(visited) == list(range(len(v)))
    mass = np.zeros(model.ns)
    grid = np.zeros((model.ns, 3))
    for p, r in enumerate(rows):
        m = (vol[p] * rho[p]) * deriv[r, 3]
        mass[nodes[r]] += m
        grid[nodes[r]] += m[:, None] * v[p]
    grid[mass > 0] /= mass[mass > 0, None]
    lag = np.zeros(len(v))
    for _ in range(sweeps):
        for p in visited:
            a = rows[p]
            idx = nodes[a]
            D = deriv[a, :3]
            L = np.eye(3) + grid[idx].T @ D
            if rho[p] > 2.0:
                j = np.linalg.det(L)
                C = np.sqrt(s.bulk) * (j - 1.0)
                tau = np.sqrt(s.bulk) * j * np.eye(3)
            else:
                u, sig, _ = np.linalg.svd(L)
                e = np.log(sig)
                C = np.sqrt(2.0 * s.mu * (e @ e) + s.lam * e.sum() ** 2 + 1.0e-16)
                tau = u @ np.diag((2.0 * s.mu * e + s.lam * e.sum()) / C) @ u.T
            g = D @ np.linalg.inv(L) @ tau.T
            den = np.sum((g * g).sum(1) / mass[idx])
            dl = -(C + lag[p] / vol[p]) / (den + 1.0 / vol[p])
            lag[p] += dl
            grid[idx] += dl * g / mass[idx, None]
    return dict(
        serial_grid_max=float(abs(grid - s.vel.numpy()).max()),
        serial_lambda_max=float(abs(lag - s.lag.numpy()).max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    wp.init()
    wp.set_device(f"cuda:{args.gpu}")
    for r, a, floor in ((2, 1, False), (4, 8, False), (4, 8, True)):
        print(json.dumps(verify(r, a, floor)), flush=True)

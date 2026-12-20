"""A closed periodic Voronoi chart on a turned vessel. Rigid cohesive cells in Bullet."""

import numpy as np
import pybullet as b
from scipy.interpolate import PchipInterpolator
from scipy.spatial import Voronoi

from .warp_materials import Cohesion


def clip(poly, z, sign):
    out = []
    for a, c in zip(poly, np.roll(poly, -1, axis=0)):
        if (a[1] - z) * sign >= 0:
            out.append(a)
        if (a[1] - z) * (c[1] - z) < 0:
            out.append(a + (c - a) * ((z - a[1]) / (c[1] - a[1])))
    return np.array(out)


def porcelain(settings, base, frames):
    """Run a private direct Bullet connection and release it even on solver errors."""
    client = b.connect(b.DIRECT)
    if client != 0:
        if client > 0:
            b.disconnect(client)
        raise RuntimeError("Run the porcelain scene in its own process")
    try:
        return _integrate(settings, base, frames)
    finally:
        b.disconnect(client)


def _integrate(settings, base, frames):
    rng = np.random.default_rng(settings["seed"])
    W = 2 * np.pi
    H = 2.39
    R = PchipInterpolator(
        [0, 0.09, 0.31, 0.83, 1.24, 1.61, 1.93, 2.08, 2.26, H],
        [0.685, 0.698, 0.87, 1.066, 1.013, 0.81, 0.55, 0.507, 0.54, 0.64],
    )
    # Mirror sites at the chart rims for flat foot and lip.
    site = np.stack(
        [
            (np.arange(18)[None, :] + rng.uniform(0.05, 0.95, (10, 18))) * W / 18,
            (np.arange(10)[:, None] + rng.uniform(0.095, 0.905, (10, 18))) * H / 10,
        ],
        -1,
    ).reshape(-1, 2)
    n = len(site)
    ring = np.vstack([site, site + [W, 0], site - [W, 0]])
    vor = Voronoi(
        np.vstack(
            [ring, ring * [1, -1] - [0, 0.04], ring * [1, -1] + [0, 2 * H + 0.04]]
        )
    )
    b.setGravity(0, 0, -98.1)
    dt = 1 / settings["steps_per_second"]
    b.setPhysicsEngineParameter(
        fixedTimeStep=dt,
        numSolverIterations=settings["iterations"],
        deterministicOverlappingPairs=1,
        contactBreakingThreshold=0.005,
    )

    def disk(r, h, z):
        col = b.createCollisionShape(b.GEOM_CYLINDER, radius=r, height=h)
        a = b.createMultiBody(0, col, basePosition=[0, 0, z])
        b.changeDynamics(
            a, -1, lateralFriction=0.44, restitution=0.06, collisionMargin=0.0006
        )
        return a

    ground = disk(3.31, 0.52, -0.26)
    ram = disk(2.11, 0.51, 3.285)
    ids = []
    cent = []
    cells = []
    uv = []
    count = []
    for i in range(n):
        poly = vor.vertices[vor.regions[vor.point_region[i]]]
        poly = clip(clip(poly, 0, 1), H, -1)
        t, z = poly.T
        rad = R(z)

        def layer(r):
            return np.stack([r * np.cos(t), r * np.sin(t), z], 1)

        xyz = np.vstack([layer(rad), layer(rad - 0.071)])
        c = xyz.mean(0)
        local = xyz - c
        # Contract the collision hull slightly relative to the glaze.
        sh = b.createCollisionShape(b.GEOM_MESH, vertices=(local * 0.97).tolist())
        area = abs(np.sum(t * np.roll(z, 1) - z * np.roll(t, 1))) * 0.5 * rad.mean()
        a = b.createMultiBody(max(0.004, area * 0.15), sh, basePosition=c)
        b.changeDynamics(
            a,
            -1,
            lateralFriction=0.48,
            restitution=0.14,
            linearDamping=0.32,
            angularDamping=0.49,
            collisionMargin=0.001,
        )
        ids.append(a)
        cent.append(c)
        cells.extend(local)
        count.append(len(poly))
        uv.extend(poly)
    cent = np.array(cent)
    bonds = {}
    for (i, j), vertices in zip(vor.ridge_points, vor.ridge_vertices):
        if i >= n and j >= n or max(i, j) >= 3 * n or -1 in vertices:
            continue
        if not 0 < vor.vertices[vertices, 1].mean() < H:
            continue
        i, j = sorted((i % n, j % n))
        if (i, j) in bonds:
            continue
        q = (cent[i] + cent[j]) / 2
        c = b.createConstraint(
            ids[i], -1, ids[j], -1, b.JOINT_FIXED, [0, 0, 0], q - cent[i], q - cent[j]
        )
        strength = rng.uniform(47, 91) * (1.28 if q[2] < 0.2 else 1)
        b.changeConstraint(c, maxForce=310, erp=0.4)
        bonds[i, j] = (c, strength)
    damage = Cohesion(bonds, cells, count)
    start = len(bonds)
    poses = []
    loads = []
    breaks = []
    impulses = []
    errors = []
    # Slow motion on the crack front, then a faster return.
    substeps = settings["substeps"]
    clock = np.rint(
        PchipInterpolator([0, 29, 50, 104, 145, 179], [0, 39, 46, 75, 119, 179])(
            np.arange(frames)
        )
        * substeps
    ).astype(int)
    index = np.arange(len(base))
    g = np.interp(clock / substeps, index, base)
    for k, h in enumerate(g):
        load = 0
        peak = 0
        err = 0
        begin = clock[k - 1] if k else -substeps
        for q in range(begin + 1, clock[k] + 1):
            z = np.interp(q / substeps, index, base)
            b.resetBasePositionAndOrientation(ram, [0, 0, z + 0.255], [0, 0, 0, 1])
            b.stepSimulation()
            hits = b.getContactPoints(ram)
            load += sum(c[9] for c in hits) / (clock[k] - begin)
            if hits:
                err = max(err, -min(c[8] for c in hits))
            peak = max(peak, sum(p[9] for p in b.getContactPoints(ground)))
            if z <= H + 0.003 or len(bonds) < start:
                gone = damage.test(b, bonds, q)
                for link in gone:
                    b.removeConstraint(bonds.pop(link)[0])
        # Split contact correction for the actual visible polyhedra, after the
        # slightly contracted Bullet hulls. Feed the configuration back into Bullet.
        if len(bonds) < start:
            damage.contact(b, ids, h)
        poses.append([np.concatenate(b.getBasePositionAndOrientation(a)) for a in ids])
        loads.append(load)
        breaks.append(start - len(bonds))
        impulses.append(peak)
        errors.append(err)
        if k % 20 == 0:
            print(
                "frame",
                k,
                "opened",
                breaks[-1],
                start,
                "platen",
                round(z, 3),
                "load",
                round(load, 2),
                flush=True,
            )
    return dict(
        pairs=np.array(damage.keys),
        maxratio=damage.maxratio,
        breakstep=damage.breakstep,
        physical_time=clock * dt,
        cells=np.array(cells),
        counts=np.array(count),
        uv=np.array(uv),
        pose=np.array(poses),
        gap=g,
        metric=np.array(breaks),
        load=np.array(loads),
        impact=np.array(impulses),
        penetration=np.array(errors),
        bonds=np.array([start]),
    )

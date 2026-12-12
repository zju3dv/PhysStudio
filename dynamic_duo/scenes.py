"""Procedural SI scenes for the Dynamic Duo. All coordinates are z-up."""
import math
import numpy as np


def settings(case, coarse=False):
    cfg = dict(case=case, h=0.002, ppc=8, seed=202412, fps=24)
    if case == "honey":
        cfg.update(
            dx=0.006 if coarse else 0.004,
            substeps=200,
            lower=[-0.26, -0.19, 0.0],
            upper=[0.39, 0.19, 0.36],
            frames=144,
            steps=750,
            pour=0.99,
            stream_radius=0.016,
            aspect=1.0,
            speed=0.55,
            height=0.31,
            feed_x=-0.084,
            slope=17.0,
            mu=1.1,
            density=1400.0,
            bulk=2e5,
            viscosity=25.0,
            fabric_density=0.43,
            stretch=1800.0,
            bend=5e-5,
            wall_friction=0.16,
            cells=48,
            cells_y=22,
        )
    elif case == "sand":
        cfg.update(
            dx=0.012 if coarse else 0.008,
            substeps=100,
            lower=[-0.42, -0.42, 0.0],
            upper=[0.42, 0.42, 0.56],
            frames=144,
            steps=840,
            mu=0.38,
            density=1600.0,
            young=2e5,
            poisson=0.25,
            friction_angle=32.0,
            fabric_density=0.47,
            stretch=5100.0,
            bend=8e-5,
            wall_friction=0.46,
            opening=0.020,
            ring=0.088,
            lift_z=0.373,
            close=0.865,
            release=1.19,
            vents=8,
            cells=40,
            self_gap=0.001,
            self_start=0.54,
            grain_radius=0.061,
            max_iter=96,
            pile_top=0.233,
            drag=1.8,
            spread=0.0,
            lower_corner=0.0,
            lift_start=0.17,
            lift_end=0.88,
            jitter=0.09,
            lattice_angle=0.0,
        )
    else:
        raise ValueError(case)
    cfg["coarse"] = coarse
    return cfg


def finalize(cfg):
    cfg["spacing"] = cfg["dx"] / cfg["ppc"] ** (1 / 3)
    cfg["upper"] = (
        np.array(cfg["lower"])
        + cfg["dx"] * np.ceil((np.array(cfg["upper"]) - cfg["lower"]) / cfg["dx"] - 1e-8)
    ).tolist()
    cfg["duration"] = cfg["steps"] * cfg["h"]
    return cfg


def cloth(c):
    sand = c["case"] == "sand"
    nx, ny = (
        ((28, 28) if c["coarse"] else (40, 40))
        if sand
        else ((28, 12) if c["coarse"] else (c["cells"], c["cells_y"]))
    )
    if sand and not c["coarse"]:
        nx = ny = c["cells"]
    u, v = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    uv = np.c_[u.ravel(), v.ravel()]
    if sand:
        rest = np.c_[0.42 * (uv - 0.5), np.full(len(uv), 0.008)]
    else:
        a = np.deg2rad(c["slope"])
        s = 0.4 * (uv[:, 0] - 0.5)
        rest = np.c_[s * np.cos(a), 0.18 * (uv[:, 1] - 0.5), 0.14 - s * np.sin(a)]
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = i + j * (nx + 1)
            b, d, e = a + 1, a + nx + 1, a + nx + 2
            if sand:
                x, y = 0.42 * ((i + 0.5) / nx - 0.5), 0.42 * ((j + 0.5) / ny - 0.5)
                # A ring of open vents around the central load.
                if (
                    min(
                        math.hypot(
                            x - c["ring"] * math.cos(k * math.tau / c["vents"]),
                            y - c["ring"] * math.sin(k * math.tau / c["vents"]),
                        )
                        for k in range(c["vents"])
                    )
                    < c["opening"]
                ):
                    continue
            faces.extend(((a, b, e), (a, e, d)) if (i + j) % 2 else ((a, b, d), (b, e, d)))
    ids, faces = np.unique(np.array(faces), return_inverse=True)
    if sand:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        tri = faces.reshape(-1, 3)
        edges = np.sort(np.c_[tri.ravel(), np.roll(tri, 1, axis=1).ravel()], axis=1)
        conn = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(ids),) * 2)
        unique, multiplicity = np.unique(edges, axis=0, return_counts=True)
        euler = len(ids) - len(unique) + len(tri)
        degree = np.bincount(unique[multiplicity == 1].ravel())
        if (degree > 2).any():
            raise ValueError(
                "Sampled hole rims touch. Change the ring, opening or grid resolution."
            )
        if connected_components(conn, directed=False)[0] != 1 or euler != 1 - c["vents"]:
            raise ValueError("The cloth mesh must have one connected surface and all vents.")
    uv = uv[ids]
    # Small corner tabs distribute traction and leave the long edges free.
    end = np.minimum(uv, 1 - uv)
    pins = (end[:, 0] <= 1.01 / nx) & (end[:, 1] <= 1.01 / ny)
    return dict(rest=rest[ids], faces=faces.reshape(-1, 3).astype("i"), uv=uv, pins=pins)


def hull_mesh(c):
    verts = []
    faces = []

    def connect(a, b):
        n = len(a)
        for i in range(n - 1):
            j = (i + 1) % n
            for f in ((a[i], a[j], b[j]), (a[i], b[j], b[i])):
                faces.append(f)

    def ring(points):
        start = len(verts)
        verts.extend(points)
        return list(range(start, len(verts)))

    # The port and starboard chines flare outward from a shallow V keel.
    hull = []
    for x, w, rise in [
        (-0.18, 0.054, 0.011),
        (-0.154, 0.068, 0.003),
        (-0.105, 0.074, 0.0),
        (-0.03, 0.075, 0.0),
        (0.052, 0.072, 0.002),
        (0.106, 0.056, 0.010),
        (0.152, 0.030, 0.028),
        (0.19, 0.0018, 0.059),
    ]:
        row = ring(
            [
                (x, k * w, 0.228 + z + rise * (1 - z / 0.094) + 0.010 * max(0.0, x / 0.19) ** 3)
                for k, z in [
                    (-1, 0.094),
                    (-0.84, 0.031),
                    (-0.61, 0.011),
                    (0.0, 0.0),
                    (0.61, 0.011),
                    (0.84, 0.031),
                    (1, 0.094),
                ]
            ]
        )
        if hull:
            connect(hull[-1], row)
        hull.append(row)
    for end, flip in ((hull[0], False), (hull[-1], True)):
        for i in range(1, len(end) - 1):
            face = (end[0], end[i], end[i + 1])
            faces.append(face[::-1] if flip else face)
    xyz = np.asarray(verts)
    xyz[:, 2] += c["water_level"] - c["draft"] - xyz[:, 2].min()
    return xyz, faces


def disk(radius, s):
    r = int(math.ceil(radius / s))
    xy = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1).T * s
    return xy[np.sum(xy * xy, 1) < radius**2]


def layers(xy, z):
    return np.c_[np.tile(xy, (len(z), 1)), np.repeat(z, len(xy))]


def inlet(c):
    r, s = c["stream_radius"], c["spacing"]
    a = math.sqrt(c["aspect"])
    xy = disk(r * max(a, 1.0 / a) + s, s)
    return xy[np.sum((xy * [a, 1.0 / a]) ** 2, axis=1) < r * r] + [c["feed_x"], 0.0]


def initial(c):
    s = c["spacing"]
    rng = np.random.default_rng(c["seed"])
    if c["case"] == "honey":
        xy = inlet(c)
        x = layers(xy, c["height"] - s * np.arange(round(0.044 / s)))
        vel = (0.0, 0.0, -c["speed"])
    elif c["case"] == "sand":
        x = layers(disk(c["grain_radius"], s), np.arange(0.008 + 1.55 * s, c["pile_top"], s))
        if c["lattice_angle"]:
            a = np.deg2rad(c["lattice_angle"])
            x[:, :2] = x[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        x += rng.uniform(-c["jitter"] * s, c["jitter"] * s, x.shape)
        vel = (0.0, 0.0, 0.0)
    else:
        raise ValueError(c["case"])
    colors = (
        rng.choice(4, len(x), p=[0.36, 0.32, 0.19, 0.13]).astype("B")
        if c["case"] == "sand"
        else np.zeros(len(x), "B")
    )
    return x, np.broadcast_to(vel, x.shape).copy(), colors


def source(c, start, end):
    # Add exactly the layers which crossed the inlet during this time interval.
    step = c["spacing"] / c["speed"]
    k0 = math.floor(start / step + 1e-8)
    k1 = math.floor(min(end, c["pour"]) / step + 1e-8)
    if k1 <= k0:
        return None
    z = c["height"] - (end - np.arange(k0 + 1, k1 + 1) * step) * c["speed"]
    return layers(inlet(c), z)


def ramp(a, b, t):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def lift(rest, t, c):
    # Move only the four corner tabs. The open interior is solved by FEM.
    up = ramp(c["lift_start"], c["lift_end"], t)
    x = rest.copy()
    x[:, :2] *= 1.0 - c["close"] * up
    x[:, 2] += c["lift_z"] * up
    corner = (rest[:, 0] > 0) & (rest[:, 1] < 0)
    release = ramp(c["release"], c["release"] + 0.38, t)
    x[corner, :2] += release * c["spread"] * np.array([1.0, -1.0])
    x[corner, 2] -= release * c["lower_corner"]
    return x


def schedule(c):
    """Keep the exact full-take step numbers for a short prefix."""
    if "timeline_frames" in c:
        return np.rint(np.linspace(0, c["timeline_steps"], c["timeline_frames"])).astype(int)[
            : c["frames"]
        ]
    return np.rint(np.linspace(0, c["steps"], c["frames"])).astype(int)

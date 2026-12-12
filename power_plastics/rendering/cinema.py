"""Render a recorded scene with a single OptiX triangle acceleration structure."""
import ctypes as ct
import json
import os
from ..records import digest, settings, write
from .build import build
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from ..simulation.hand import mesh
from functools import lru_cache
from scipy.spatial import cKDTree


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-9)


def lathe(profile, n=192, hexagon=False):
    """The profile travels outward on the bottom, then upward on the outside."""
    parts = []
    theta = np.arange(n + 1) * 2.0 * np.pi / n + (np.pi / 6.0 if hexagon else 0.0)
    a, b = np.cos(theta), np.sin(theta)
    if hexagon:
        a /= 0.8660254038
        b /= 0.8660254038

    def ring(r, y):
        return np.stack([r * a, np.full_like(a, y), r * b], 1)

    def pair(d, e):
        return np.stack(
            [np.stack([d[:-1], e[:-1], e[1:]], 1), np.stack([d[:-1], e[1:], d[1:]], 1)]
        ).reshape(-1, 3, 3)

    for q, p in zip(profile, profile[1:]):
        d, e = ring(*q), ring(*p)
        tri = pair(d, e)
        if hexagon:
            nor = np.zeros_like(tri)
        else:
            nor = pair(ring(p[1] - q[1], q[0] - p[0]), ring(p[1] - q[1], q[0] - p[0]))
        good = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-8
        parts.append((tri[good], nor[good]))
    return tuple(np.concatenate(m).astype("f") for m in zip(*parts))


@lru_cache(maxsize=3)
def props(scene):
    if scene == 0:
        glass = lathe(
            [
                (0, -0.495),
                (12.25, -0.495),
                (12.33, -0.415),
                (12.33, 12.94),
                (12.27, 13),
                (12.03, 13),
                (12, 12.97),
                (12, 0.04),
                (11.96, 0),
                (0, 0),
            ],
            6,
            True,
        )
        return [(glass, 2)]
    if scene == 2:
        return [(mesh(), 6)]
    y, r, b = 12.55, 2.29, 2.52
    nozzle = lathe(
        [
            (0, y + 0.91),
            (r, y + 0.91),
            (r, y + 0.04),
            (r + 0.024, y + 0.012),
            (r + 0.045, y),
            (b - 0.048, y),
            (b - 0.016, y + 0.009),
            (b, y + 0.04),
            (b, y + 0.105),
            (b + 0.017, y + 0.122),
            (b + 0.017, 42),
            (0, 42),
        ]
    )
    rim = [
        (14.5 + 0.42 * np.cos(t), 5.0 + 0.42 * np.sin(t)) for t in np.linspace(-0.675, 2.466, 24)
    ]
    bowl = lathe(
        [
            (0.0, -0.54),
            (10.29, -0.54),
            (10.56, -0.49),
            (10.81, -0.28),
            *rim,
            (10.06, 0.14),
            (9.89, 0.045),
            (9.66, 0.0),
            (0.0, 0.0),
        ]
    )
    return [(bowl, 4), (nozzle, 5)]


def scene_mesh(root, scene, i, exposure):
    filename = f"{i:04d}.npz"
    with np.load(root / "foam" / filename) as q:
        tri = q["tri"]
        owner = q["owner"]
        neighbor = q["neighbor"]
    with np.load(root / "simulation" / "frames" / filename) as q:
        x = q["x"]
        if scene == 0:
            vel = q["v"]
    normal = np.zeros_like(tri)
    air = neighbor == -1
    normal[air] = normalize(tri[air] - x[owner[air], None, :])
    tag = air.astype("i")
    parts = list(props(scene))
    if scene == 1:
        with np.load(root / "water" / filename) as w:
            parts.append(((w["tri"], w["normals"]), 3))
    triangles = [tri]
    normals = [normal]
    tags = [tag]
    for (t, n), m in parts:
        triangles.append(t)
        normals.append(n)
        tags.append(np.full(len(t), m, "i"))
    t, n, m = (np.ascontiguousarray(np.concatenate(a)) for a in (triangles, normals, tags))
    t1 = t
    if scene == 0:
        # A shared vertex gets the same instantaneous velocity in every incident
        # film. Use a locally interpolated particle velocity for its two keys.
        vel_lattice = cKDTree(x)
        points = tri.reshape(-1, 3)
        codes = points.view("V12").ravel()
        _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
        dd, j = vel_lattice.query(points[first], k=4)
        weights = 1.0 / np.maximum(dd, 0.03) ** 2
        drift = (weights[:, :, None] * vel[j]).sum(1) / weights.sum(1, keepdims=True)
        drift = drift[inverse].astype("f").reshape(tri.shape) * (0.5 * exposure)
        t1 = t.copy()
        t[: len(tri)] -= drift
        t1[: len(tri)] += drift
    return t, t1, n, m


def camera(scene, progress, w):
    t = progress**2 * (3.0 - 2.0 * progress)
    if scene == 0:
        yaw = -6.7 + 5.0 * t
        angle = 36.1 - 6.1 * t
        width = 55.45 - 3.48 * t
        center = [0, 5.98 - 0.49 * t, 0]
        f = 1.64
    elif scene == 1:
        yaw = -5.0 + 10.0 * t
        angle = 30.5 - 3.5 * t**3
        width = 49.20 + 6.1 * t**5
        center = [0, 2.60 + 1.11 * t - 3.46 * t**6, 0.0]
        f = 1.90
    else:
        yaw = 30.0 + 4.8 * t
        angle = 18.8 - 3.25 * t
        width = 37.5 - 3.34 * t + 1.85 * t**4
        fall = min(progress / 0.43, 1.0)
        center = [
            1.26 + 0.51 * t,
            10.85 - 3.40 * fall**2 * (3.0 - 2.0 * fall) - 1.92 * t**3,
            1.45,
        ]
        f = 1.95
    a, e = np.deg2rad([yaw, angle])
    eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    h = normalize(np.cross([0.0, 1.0, 0.0], eye))
    return np.r_[center + eye * width * f, -eye, h, np.cross(eye, h), w * f]


def photograph(raw, exposure):
    x = raw * exposure
    x = x * (1.0 + 0.12 * x) / (1.0 + x)
    image = 255.0 * np.where(
        x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0.0) ** (1.0 / 2.4) - 0.055
    )
    im = Image.fromarray(np.clip(image + 0.5, 0, 255).astype("uint8"))
    # Small optical diffusion lobe, in addition to the sampled aperture.
    return Image.blend(im, im.filter(ImageFilter.GaussianBlur(im.width * 0.0021)), 0.121)


def render(root, cfg, dest, indices, width, samples, cache):
    lib_path, code = build(cache)
    lib = ct.CDLL(str(lib_path))
    lib.start.argtypes = [ct.c_int, ct.c_char_p]
    ptr = np.ctypeslib.ndpointer(dtype="f", flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(dtype="i", flags="C_CONTIGUOUS")
    lib.draw.argtypes = [
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ints,
        ptr,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ptr,
    ]
    if lib.start(0, os.fsencode(code)) != 0:
        raise RuntimeError("OptiX initialization failed")
    w, h = width, width * 9 // 16
    scene = cfg["id"]
    shot = json.loads(Path(__file__).with_name("shots.json").read_text())[cfg["name"]]
    spp = samples or shot["spp"]
    src = json.loads((root / "surfaces.json").read_text())
    if src["source"] != digest(root / "audit.json") or src["settings"] != digest(
        root / "foam/config.json"
    ):
        raise ValueError("Surfaces do not match this simulation")
    dest.mkdir(parents=True, exist_ok=True)
    config = dict(
        scene=cfg["name"],
        width=w,
        height=h,
        spp=spp,
        shot=shot,
        surfaces=digest(root / "surfaces.json"),
        ptx=digest(code),
        library=digest(lib_path),
        cinema=digest(Path(__file__)),
        hand=digest(Path(__file__).parent.parent / "simulation/hand.py"),
    )
    settings(dest / "settings.json", config)
    raw = np.zeros((h, w, 3), "f")
    for i in indices:
        path = dest / f"{i:04d}.png"
        record = path.with_suffix(".json")
        if (
            path.exists()
            and record.exists()
            and digest(path) == json.loads(record.read_text())["sha256"]
        ):
            continue
        for key in ("foam", "water") if scene == 1 else ("foam",):
            meshfile = root / key / f"{i:04d}.npz"
            if digest(meshfile) != src[key][i]["sha256"]:
                raise ValueError(f"Mesh changed since reconstruction: {meshfile}")
        t, t1, n, m = scene_mesh(root, scene, i, cfg["stride"] * shot["shutter"])
        # A prefix shot follows the original 144-frame camera trajectory.
        view = camera(scene, i / 143.0, w)
        params = np.r_[view, shot["film"], shot["light"], shot["haze"], shot["rough"]].astype("f")
        if lib.draw(len(t), t, t1, n, m, raw, w, h, spp, scene, params) != 0:
            raise RuntimeError("OptiX launch failed")
        if not np.isfinite(raw).all():
            raise RuntimeError("Nonfinite radiance")
        im = photograph(raw, shot["exposure"])
        tmp = path.with_suffix(".partial")
        im.save(tmp, format="PNG", compress_level=2)
        tmp.replace(path)
        write(record, dict(frame=i, triangles=len(t), sha256=digest(path)))
        print(cfg["name"], "rendered", i, flush=True)
        del t, t1, n, m

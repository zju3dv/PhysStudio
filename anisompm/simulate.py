"""Run a named 3D AnisoMPM experiment, writing replayable particle frames."""
import json
import math
from dataclasses import asdict
import time

import numpy as np
import warp as wp

from . import mpm
from .model import Material
from .prepare import OFFSETS
from .fetch import digest
from . import HERE, PRESETS
from .presets import SCENE_ID, load, frame_matrix, morton, control


def initialize(params, assets, device):
    src = assets / (params.name + ".npz")
    with np.load(src) as a:
        x = a["x"]
        ids = a["ids"] if "ids" in a else np.zeros(len(x), np.int32)
        volumes = np.atleast_1d(a["volume"])
    counts = np.bincount(ids)
    volumes = volumes / counts
    dx = float((params.dx or (volumes[0] * 7) ** (1.0 / 3.0)) * params.dx_scale)
    order = morton(x, dx)
    restore = np.argsort(order)
    F = frame_matrix(params.name, x[order], params.mode)
    props = []
    constants = []
    for prop, vol in zip(params.materials, volumes):
        mat = Material()
        values = prop.params(float(vol))
        for key, v in values.items():
            setattr(mat, key, v)
        props.append(mat)
        constants.append(values)
    s = mpm.State()
    s.x = wp.array(x[order], dtype=wp.vec3, device=device)
    s.v = wp.zeros(len(x), dtype=wp.vec3, device=device)
    s.F = wp.array(F, dtype=wp.mat33, device=device)
    s.d = wp.zeros(len(x), dtype=wp.float32, device=device)
    s.h = wp.zeros_like(s.d)
    s.mat = wp.array(ids[order], dtype=int, device=device)
    s.props = wp.array(props, dtype=Material, device=device)
    s.failures = wp.zeros(1, dtype=int, device=device)
    g = mpm.Grid()
    g.dx = dx
    g.idh = 1.0 / dx
    world = np.array(OFFSETS.get(params.name, (2.0, 2.0, 2.0)))
    base = np.floor((world + params.lower) / dx)
    shape = np.ceil((world + params.upper) / dx - base).astype(int)
    g.offset = wp.vec3(*(world / dx - base))
    g.nx, g.ny, g.nz = map(int, shape)
    g.mass_min = min(m.mass for m in props) * params.min_mass
    grid_size = int(np.prod(shape))
    g.mass = wp.zeros(grid_size, dtype=float, device=device)
    g.momentum = wp.zeros(grid_size, dtype=wp.vec3, device=device)
    g.damage = wp.zeros_like(g.mass)
    g.weight = wp.zeros_like(g.mass)
    c = mpm.Settings()
    c.steps = wp.zeros(1, dtype=int, device=device)
    nstep = int(math.ceil(1.0 / params.fps / params.dt_max - 1.0e-9))
    c.dt = 1.0 / params.fps / nstep
    c.scene = SCENE_ID[params.name]
    c.l2 = params.length**2
    c.bias = wp.vec3(*params.bias)
    c.right = wp.vec4(*params.right)
    for key in (
        "gravity",
        "floor",
        "friction",
        "history",
        "zeta",
        "cubic",
        "t_grip",
        "grip_radius",
        "speed",
        "lift",
        "stop",
        "t0",
    ):
        setattr(c, key, getattr(params, key))
    info = dict(
        constants=constants,
        count=len(x),
        per_material=counts.tolist(),
        grid=shape.tolist(),
        dx=dx,
        substeps=nstep,
        dt=c.dt,
        offset=list(g.offset),
        asset=src.name,
        asset_sha256=digest(src),
        warp=wp.__version__,
        device=wp.get_device(device).name,
    )
    return s, g, c, restore, info


def runner(s, g, c, nstep, device, capture=True):
    def step():
        mpm.substep(s, g, c, device)

    if not capture:

        def once():
            for _ in range(nstep):
                step()

        return once
    wp.load_module(module=mpm, device=device)
    # Batch launches to avoid host synchronization and launch latency.
    size = min(nstep, 8)

    def record(k):
        with wp.ScopedCapture(device=device) as cap:
            for _ in range(k):
                step()
        return cap.graph

    graph = record(size)
    remainder = record(nstep % size) if nstep % size else None

    def replay():
        for _ in range(nstep // size):
            wp.capture_launch(graph)
        if remainder is not None:
            wp.capture_launch(remainder)

    return replay


def diagnostics(s, last, dx, dt):
    d = s.d.numpy()
    x = s.x.numpy()
    v = s.v.numpy()
    F = s.F.numpy()
    if not (
        np.isfinite(s.h.numpy()).all()
        and np.isfinite(d).all()
        and np.isfinite(x).all()
        and np.isfinite(F).all()
        and np.isfinite(v).all()
    ):
        raise ValueError("Non-finite MPM state")
    j = np.einsum("ij,ij->i", F[:, 0], np.cross(F[:, 1], F[:, 2]))
    peak = float(np.sqrt(np.max(np.einsum("ij,ij->i", v, v))))
    stats = dict(
        mean=float(d.mean()),
        maximum=float(d.max()),
        broken=int(np.count_nonzero(d > 0.9)),
        affected=int(np.count_nonzero(d > 0.1)),
        reversals=int(np.count_nonzero(d < last - 1.0e-7)),
        Jmin=float(j.min()),
        Jmax=float(j.max()),
        inverted=int(np.sum(j <= 0.0)),
        vmax=peak,
        CFL=peak * dt / dx,
        lo=x.min(0).tolist(),
        hi=x.max(0).tolist(),
        outside=int(s.failures.numpy()[0]),
    )
    if stats["reversals"] or stats["outside"] or stats["inverted"] or d.max() > 1 or d.min() < 0:
        raise ValueError(stats)
    return stats, d.copy(), (x, d, F, v)


def save(path, fields, restore, full, s):
    x, d, F, v = fields
    arrays = dict(x=x[restore], d=d[restore], F=F[restore])
    if full:
        arrays.update(v=v[restore], h=s.h.numpy()[restore])
    else:
        arrays["F"] = arrays["F"].astype("e")
    with path.with_suffix(".partial").open("wb") as f:
        np.savez(f, **arrays)
    path.with_suffix(".partial").replace(path)


def _checkpoint(folder, step):
    return folder / "checkpoints" / f"{step:04d}.npz"


def _restore(s, c, state, step, substeps, restore):
    order = np.argsort(restore)
    with np.load(state) as z:
        for field in ("x", "F", "d", "v", "h"):
            arr = z[field]
            if arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f"Bad checkpoint field {field} in {state}")
            getattr(s, field).assign(arr[order])
    c.steps.assign(np.array([step * substeps], dtype=np.int32))


def simulate(root, case, frames, resume=False, device="cuda:0"):
    """Integrate from rest through the chosen shot, retaining all settling steps."""
    spec = PRESETS[case]
    first = spec["first"]
    count = frames if frames is not None else spec["frames"]
    last = spec["simulation_end"] if count == spec["frames"] else first + count - 1
    start = first if case == "pork" else 0
    shot = load(case, spec["settings"])
    out = root / "replay" / case
    if out.exists() and not resume:
        raise FileExistsError(f"Choose a fresh output or resume the same recording in {out}")
    wp.init()
    wp.set_device(device)
    s, g, c, restore, info = initialize(shot, root / "assets", device)
    if info["count"] != spec["particles"]:
        raise ValueError("Unexpected particle count")
    nsteps = info["substeps"]
    info.update(
        config=asdict(shot),
        first=start,
        last=last,
        film_first=first,
        film_frames=count,
        sources={
            name: digest(HERE / name)
            for name in ["mpm.py", "model.py", "presets.py", "simulate.py", "presets.json"]
        },
    )
    start_time = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    for directory in ("checkpoints", "frames"):
        (out / directory).mkdir(exist_ok=True)
    config = out / "config.json"
    diag = out / "diagnostics.jsonl"
    done = out / "complete.json"
    frame0 = 0
    if config.exists():
        if json.loads(config.read_text()) != json.loads(json.dumps(info)):
            raise ValueError(
                "Use the same preset, duration, device type, sources and assets when resuming"
            )
        if done.exists():
            print("Already complete", out)
            return
        if (root / "mesh" / "main" / case).exists():
            raise ValueError("Cannot change states underlying a meshed run")
        available = sorted((out / "checkpoints").glob("[0-9][0-9][0-9][0-9].npz"))
        if available:
            state = available[-1]
            frame0 = int(state.stem)
            _restore(s, c, state, frame0, nsteps, restore)
        prior = []
        if diag.exists():
            for line in diag.read_text().splitlines():
                if len(prior) >= frame0:
                    break
                if json.loads(line)["frame"] != len(prior):
                    raise ValueError("Discontinuous diagnostics")
                prior.append(line + "\n")
        if len(prior) != frame0:
            raise ValueError("Incomplete diagnostics before checkpoint")
        temp = diag.with_suffix(".tmp")
        temp.write_text("".join(prior))
        temp.replace(diag)
    else:
        if diag.exists() or any((out / "frames").iterdir()):
            raise ValueError("Missing simulation configuration")
        config.write_text(json.dumps(info, indent=2) + "\n")
    advance = runner(s, g, c, nsteps, device, capture=device.startswith("cuda"))
    print(
        case,
        info["count"],
        "particles, grid",
        info["grid"],
        "step",
        info["dt"],
        "start",
        frame0,
        flush=True,
    )
    last_d = s.d.numpy().copy()
    # Only the checkpoints need unquantized F, v and H. Retain the original
    # high-precision surface samples at the same cadence as the films.
    cadence = {"pork": 8, "meat": 24, "orange": 48}[case]
    with diag.open("a") as fd:
        for k in range(frame0, last + 1):
            if k > frame0:
                advance()
            wp.synchronize_device(device)
            stats, last_d, fields = diagnostics(s, last_d, info["dx"], info["dt"])
            t = k / shot.fps + shot.t0
            stats.update(
                frame=k, time=t, controls=control(shot, t).tolist(), steps=int(c.steps.numpy()[0])
            )
            if stats["steps"] != k * nsteps:
                raise ValueError("Wrong number of substeps")
            if k >= start:
                full = (
                    k > start and k % cadence == 0 and not (case == "meat" and k == 24)
                ) or k == spec["simulation_end"]
                save(out / "frames" / f"{k:04d}.npz", fields, restore, full, s)
            fd.write(json.dumps(stats) + "\n")
            fd.flush()
            if k % 24 == 0 or k in (first, last):
                save(_checkpoint(out, k), fields, restore, True, s)
            print(
                f"{case} {k}/{last} t={t:.3f} d>0.9: {stats['broken']} Jmin={stats['Jmin']:.4g}",
                flush=True,
            )
    report = dict(
        steps=(last - frame0) * nsteps,
        last=last,
        elapsed=time.perf_counter() - start_time,
        resumed_at=frame0,
        config_sha256=digest(config),
    )
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(done)

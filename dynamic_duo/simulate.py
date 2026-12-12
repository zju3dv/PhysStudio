"""Run the Li et al. time split and record both simulated and visible states."""
import json
import hashlib
import math
import os
from pathlib import Path
import time
import shutil
import numpy as np
import warp as wp

from . import scenes, checkpoint
from .fem import FEM
from .mpm import MPM


def save(path, **fields):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **fields)
    tmp.replace(path)


def snapshot(out, case):
    src = Path(__file__).resolve().parent
    (out / "source").mkdir()
    hashes = {}
    sources = ["simulate.py", "scenes.py", "mpm.py", "fem.py", "fem_ipc.cpp"]
    sources.append("checkpoint.py")
    if os.environ.get("DUO_CUDA_PCG") == "1":
        sources.append("pcg.cu")
    for name in sources:
        dst = out / "source" / name
        shutil.copyfile(src / name, dst)
        hashes[name] = hashlib.sha256(dst.read_bytes()).hexdigest()
    return hashes


def run(c, out, device, resume=False):
    start = time.perf_counter()
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
        (out / "frames").mkdir()
        hashes = snapshot(out, c["case"])
    elif c["cuda_pcg"] != (os.environ.get("DUO_CUDA_PCG") == "1"):
        raise ValueError("Use the recorded PCG backend")
    case = c["case"]
    h = c["h"]
    N = c["substeps"]
    c["cuda_pcg"] = os.environ.get("DUO_CUDA_PCG") == "1"
    if c["cuda_pcg"]:
        if str(wp.get_device(device)) != "cuda:0":
            raise ValueError("Use CUDA_VISIBLE_DEVICES to select the device and pass cuda:0")
        c["pcg_arch"] = os.environ.get("DUO_ARCH", "sm_86")
    geo = scenes.cloth(c)
    rest = geo["rest"]
    faces = geo["faces"]
    x, v, colors = scenes.initial(c)
    nmax = len(x)
    if case == "honey":
        nmax += (math.ceil(c["pour"] * c["speed"] / c["spacing"]) + 2) * len(scenes.inlet(c))
    if not resume:
        c.update(
            capacity=nmax,
            initial=len(x),
            vertices=len(rest),
            triangles=len(faces),
            source_sha256=hashes,
            dt_mpm=h / N,
            warp_version=wp.__version__,
            device=str(wp.get_device(device)),
        )
        (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
        save(out / "static.npz", **geo)
    keys = (
        "density",
        "dx",
        "ppc",
        "lower",
        "upper",
        "bulk",
        "viscosity",
        "wall_friction",
        "young",
        "poisson",
        "friction_angle",
    )
    kw = {k: c[k] for k in keys if k in c}
    if case == "honey":
        kw.update(inlet_z=c["height"] - 0.020, inlet_speed=c["speed"])
    m = MPM(case, nmax, device=device, **kw)
    options = dict(
        density=c["fabric_density"],
        stretch=c["stretch"],
        bend=c["bend"],
        damping=c.get("drag", 1.8),
        max_iter=c.get("max_iter", 40),
    )
    fem = FEM(rest, faces, geo["pins"], radius=m.radius, mu=c["mu"], floor_z=0.0, **options)
    states = scenes.schedule(c)
    assert len(np.unique(states)) == c["frames"]
    frames = {s: i for i, s in enumerate(states)}
    print(
        "setup",
        case,
        "particles",
        len(x),
        nmax,
        "FEM",
        len(rest),
        "steps",
        c["steps"],
        "N",
        N,
        flush=True,
    )
    stats = {}
    if resume:
        hist, first = checkpoint.recover(c, out, states)
        with np.load(out / "frames" / f"{len(hist)-1:05d}.npz") as data:
            checkpoint.restore(m, data)
            fem.x, fem.v, fem.pinned = data["fem"], data["fem_v"], data["pinned"]
            hat = data["xhat"]
        if case == "honey" and first * h >= c["pour"]:
            m.stop_inlet()
        start -= hist[-1]["elapsed"]
    else:
        m.add(x, v)
        hist = []
        first = 0
        hat = x.copy()

    def record(step):
        diag = m.diagnostics()
        if not diag["finite"] or diag["escapes"] or diag["inversions"] or diag["max_speed"] > 35:
            raise FloatingPointError(diag)
        pos = m.x.numpy()[: m.n]
        vel = m.v.numpy()[: m.n]
        ext = fem.external(pos, hat) if step else pos
        i = frames[step]
        arr = dict(
            x=ext,
            x_internal=pos,
            xhat=hat,
            v=vel,
            t=step * h,
            step=step,
            fem=fem.x,
            fem_v=fem.v,
            J=m.J.numpy()[: m.n],
            color=colors if case == "sand" else np.zeros(m.n, "B"),
            contact=fem.contact,
            pinned=fem.pinned,
            C=m.C.numpy()[: m.n],
            log_j=m._s.log_j.numpy()[: m.n],
        )
        if case == "sand":
            arr.update(F=m.F.numpy()[: m.n], stress=m._s.stress.numpy()[: m.n])
        save(out / "frames" / f"{i:05d}.npz", **arr)
        row = dict(
            step=step,
            frame=i,
            t=step * h,
            external_count=fem.external_count,
            max_correction=float(np.linalg.norm(pos - ext, axis=1).max()),
            displacement=float(np.linalg.norm(fem.x - rest, axis=1).max()),
            **diag,
            **stats,
            elapsed=time.perf_counter() - start,
        )
        hist.append(row)
        with (out / "frames.jsonl").open("a") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            f"{i} t={step*h:.3f} n={m.n} contact={stats.get('contacts',0)} it={stats.get('newton',0)}"
            f" vmax={diag['max_speed']:.2f} J={diag['min_J']:.3f}..{diag['max_J']:.3f}"
            f" com={fem.com.round(4)} wall={row['elapsed']:.2f}",
            flush=True,
        )

    if not resume:
        record(0)
    with (out / "steps.jsonl").open("a" if resume else "x", buffering=1) as fp:
        for k in range(first + 1, c["steps"] + 1):
            t = k * h
            args = {}
            if case == "sand":
                args["targets"] = scenes.lift(rest, t, c)
                if t > c["self_start"]:
                    fem.self_dhat = c["self_gap"]
                    fem.self_mu = 0.10
                if t > c["release"] and not c["lower_corner"]:
                    fem.pinned[(rest[:, 0] > 0) & (rest[:, 1] < 0)] = False
            before = time.perf_counter()
            px = m.x.numpy()[: m.n]
            pv = m.v.numpy()[: m.n]
            fn, ft, vb, hat, stats = fem.step(px, pv, m.mass, h, N, xhat=hat, **args)
            stats["fem_seconds"] = time.perf_counter() - before
            stats["contact_N"] = fem.contact.sum(0).tolist()
            fp.write(json.dumps(dict(step=k, **stats), allow_nan=False) + "\n")
            m.set_contact(fn, ft, vb)
            m.advance(h, N)
            if case == "honey":
                emit = scenes.source(c, (k - 1) * h, t)
                if emit is not None:
                    m.add(emit, (0.0, 0.0, -c["speed"]))
                    hat = np.vstack((hat, emit))
                if (k - 1) * h < c["pour"] <= t:
                    m.stop_inlet()
            if k in frames:
                record(k)
    summary = dict(
        case=case,
        elapsed=time.perf_counter() - start,
        frames=len(hist),
        last=hist[-1],
        max_speed=max(r["max_speed"] for r in hist),
        peak_contacts=max(r.get("contacts", 0) for r in hist),
    )
    (out / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("complete", out, flush=True)

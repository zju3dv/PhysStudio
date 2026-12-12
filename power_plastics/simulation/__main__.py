"""Run one full-resolution simulation, optionally stopping at an earlier frame."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import warp as wp

from . import scenes, solver
from .orientation import OrientedSimulator


STATE_FIELDS = ("x", "v", "J", "fe", "affine", "scale")


def sources():
    here = Path(__file__).parent
    paths = ("__main__.py", "solver.py", "orientation.py", "scenes.py", "hand.py", "presets.json")
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in paths}


def write_text(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def write_arrays(path, data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def resume_state(out, cfg, initial):
    """Verify the same build, scene, initial particles and contiguous frame prefix."""
    saved = json.loads((out / "config.json").read_text())
    if saved != dict(cfg, frames=saved["frames"]):
        raise ValueError(
            "Resume requires the same scene, parameters, Warp version and simulation sources"
        )
    if cfg["frames"] < saved["frames"]:
        raise ValueError("Cannot shorten a run with --resume")
    with np.load(out / "initial.npz") as data:
        for key, a in initial.items():
            old = data[key]
            if a.dtype != old.dtype or not np.array_equal(a, old):
                raise ValueError(f"Initial array {key} differs from the requested scene")
    log = out / "metrics.jsonl"
    frames = out / "frames"
    records = log.read_text().splitlines()
    # A completed NPZ can precede its log update if the process was interrupted.
    pending = log.with_suffix(".tmp")
    if pending.exists() and (frames / f"{len(records):04d}.npz").exists():
        extra = pending.read_text().splitlines()
        if extra[:-1] == records and len(extra) == len(records) + 1:
            records = extra
    expected = {f"{i:04d}.npz" for i in range(len(records))}
    actual = {f.name for f in frames.glob("*.npz") if not f.name.endswith(".tmp.npz")}
    if actual != expected or len(records) > saved["frames"]:
        raise ValueError("Cannot resume a noncontiguous or inconsistent frame sequence")
    for i, line in enumerate(records):
        row = json.loads(line)
        n = np.searchsorted(initial["birth"], (i + 1) * cfg["stride"])
        if row["i"] != i or row["n"] != n:
            raise ValueError(f"Metrics for frame {i} disagree with the birth schedule")
    previous = {}
    if records:
        with np.load(frames / f"{len(records)-1:04d}.npz") as last:
            for key in STATE_FIELDS:
                shape = (n, 3, 3) if key in ("fe", "affine") else (n, 3) if key in ("x", "v") else (n,)
                a = last[key]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError(f"Invalid {key} in the last checkpoint")
                previous[key] = a
            if previous["J"].min() <= 0:
                raise ValueError("Last checkpoint has inverted material")
    if pending.exists() and len(records) > len(log.read_text().splitlines()):
        pending.replace(log)
    return records, previous


def metrics(cfg, i, state, initial, steps, err, start):
    x, v, J = state["x"], state["v"], state["J"]
    n = len(x)
    if not all(np.isfinite(a).all() for a in state.values()) or J.min() <= 0:
        raise RuntimeError(f"Non-finite or inverted material at frame {i}")
    foam = initial["rho"][:n] < 2
    stats = dict(
        i=i,
        n=n,
        t=round(time.monotonic() - start, 2),
        ratio=float(np.average(J, weights=initial["V"][:n])),
        J=[float(J.min()), float(J.max())],
        y=[float(x[:, 1].min()), float(x[:, 1].max())],
        u=float(np.linalg.norm(v, axis=1).max()),
        err95=float(np.quantile(err, 0.95)),
        errmax=float(err.max()),
        surface=np.percentile(x[foam, 1], [5, 50, 95]).tolist(),
        transport_steps=steps,
    )
    if cfg["name"] == "palm":
        stats.update(
            above=int((x[:, 1] >= 6.0).sum()),
            below=int((x[:, 1] < 3.0).sum()),
            span=np.ptp(x, axis=0).tolist(),
            mean=x.mean(0).tolist(),
        )
    else:
        r = np.linalg.norm(x[:, ::2], axis=1)
        stats.update(r=float(r.max()), outside=int((r > 15.0).sum()))
        boundary = r.max() > 36.0 if cfg["name"] == "flush" else abs(x[:, ::2]).max() > 38.0
        if stats["u"] > 2.0 or boundary or x[:, 1].max() > 48.0:
            raise RuntimeError(f"Domain guard triggered at frame {i}")
    return stats


def run(scene, out, frames, resume):
    cfg = scenes.preset(scene)
    # Build the entire birth schedule before limiting the output duration.
    initial = scenes.initial(cfg)
    cfg.update(frames=frames, warp=wp.__version__, sources=sources())
    log = out / "metrics.jsonl"
    if resume:
        records, previous = resume_state(out, cfg, initial)
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} is not empty. Use --resume or choose a new output directory.")
        (out / "frames").mkdir(parents=True)
        write_arrays(out / "initial.npz", initial)
        log.touch()
        records, previous = [], {}
    write_text(out / "config.json", json.dumps(cfg, indent=2))
    if len(records) == frames:
        print(f"{scene}: all {frames} frames already complete")
        return

    cls = OrientedSimulator if scene == "flush" else solver.Simulator
    sim = cls(cfg, initial["x"], initial["v"], initial["V"], initial["rho"])
    s = sim.s
    birth = initial["birth"]
    if "initial_scale" in cfg:
        s.scale.assign(np.where(birth > 0, cfg["initial_scale"], 0.18).astype("f"))
    for key, values in previous.items():
        field = getattr(s, key)
        a = field.numpy()
        a[: len(values)] = values
        field.assign(a)

    start = time.monotonic()
    tool = np.zeros((2, 3), "f")
    if scene != "palm":
        tool[0, 1] = 50.0
    for i in range(len(records), frames):
        steps = []
        for t in range(i * cfg["stride"], (i + 1) * cfg["stride"]):
            n = int(np.searchsorted(birth, t, side="right"))
            if scene == "flush":
                sim.oriented_step(n, t)
            else:
                sim.step(n, tool)
            err = s.err.numpy()[:n]
            steps.append([t, n, sim.last_sinkhorn, float(err.max())])
        state = {k: getattr(s, k).numpy()[:n] for k in STATE_FIELDS}
        row = metrics(cfg, i, state, initial, steps, err, start)
        # Publish frames atomically. The pending log also permits recovery
        # if execution stops between the two renames.
        records.append(json.dumps(row, allow_nan=False))
        pending = log.with_suffix(".tmp")
        pending.write_text("\n".join(records) + "\n")
        write_arrays(out / "frames" / f"{i:04d}.npz", state)
        pending.replace(log)
        print(
            f"{scene} {i+1}/{frames}  sites={n}  volume={row['ratio']:.6f}  "
            f"residual={row['errmax']:.6g}  elapsed={row['t']:.2f}s",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=scenes.BUILDERS)
    p.add_argument("--output", type=Path, required=True, help="Directory for the simulation state")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    p.add_argument("--frames", type=int, default=144, help="Total frame count (1 to 144)")
    p.add_argument("--resume", action="store_true", help="Continue or extend a matching saved run")
    args = p.parse_args()
    if not 1 <= args.frames <= 144:
        p.error("--frames must be between 1 and 144")
    wp.init()
    wp.set_device(f"cuda:{args.gpu}")
    run(args.scene, args.output, args.frames, args.resume)


if __name__ == "__main__":
    main()

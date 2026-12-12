"""Save all material states for replay and independent checks."""
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
import warp as wp
from .solver import Anthesis
from .model import DEFAULT_STEPS, PRESETS


def run(c, dest, frames, device):
    if not 2 <= frames <= c.get("total_steps", DEFAULT_STEPS) + 1:
        raise ValueError("Each sample requires a distinct time step")
    dest.mkdir(parents=True)
    src = dest / "source"
    src.mkdir()
    code = {}
    for name in ["solver.py", "model.py", "presets.json", "simulate.py"]:
        f = Path(__file__).with_name(name)
        shutil.copyfile(f, src / name)
        code[name] = hashlib.sha256(f.read_bytes()).hexdigest()
    a = Anthesis(c, device)
    cfg = dict(
        c,
        total_steps=a.total,
        frames=frames,
        segments=a.n,
        device=device,
        warp=wp.__version__,
        source_sha256=code,
    )
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))
    data = {}
    for i, t in enumerate(np.linspace(0, 1, frames)):
        state = a.advance(t)
        for key, v in state.items():
            data.setdefault(key, []).append(v)
    data = {k: np.stack(v) for k, v in data.items()}
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(dest / "states.npz", params=a.params, **data)
    radius = data["rz"][:, :, -1, 0]
    report = dict(
        petals=sum(c["counts"]),
        sepals=c["sepals"],
        frames=frames,
        min_radius=float(data["rz"][:, :, :, 0].min()),
        max_radius=float(data["rz"][:, :, :, 0].max()),
        spread_mm=np.round(
            np.percentile(radius, 90, axis=1)[:: max(1, (frames - 1) // 6)], 2
        ).tolist(),
        min_pressure=float(data["pressure"].min()),
        peak_residual_rad=float(data["residual"].max()),
        max_delta_angle=float(abs(np.diff(data["angle"], axis=0)).max()),
        final_opening=float(data["grow"][-1].mean()),
        max_contact=float(data["contact"].max()),
    )
    (dest / "audit.json").write_text(json.dumps(report, indent=2))
    print(dest, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--case", choices=PRESETS, nargs="+", default=list(PRESETS))
    p.add_argument("--frames", type=int, default=168)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--water", type=float, default=1.0)
    p.add_argument("--stiffness", type=float, default=1.0)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if (
        args.steps < DEFAULT_STEPS
        or not 2 <= args.frames <= args.steps + 1
        or not 0 <= args.water <= 1
        or not 0.4 <= args.stiffness <= 10
    ):
        p.error("Invalid growth parameters")
    wp.init()
    for k in args.case:
        c = dict(PRESETS[k], case=k, water=args.water, stiffness=args.stiffness)
        if args.seed is not None:
            c["seed"] = args.seed
        c["total_steps"] = args.steps
        run(c, args.dest / k, args.frames, args.device)

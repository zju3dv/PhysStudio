"""Record counterflow smoke as persistent Gaussian centers without video inputs."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp

from .flow import Jet, Mac, initialize


@dataclass
class Study:
    n: int = 128
    y0: float = 0.76
    radius: float = 0.094
    speed: float = 1.0
    ratio: float = 0.984
    swirl: float = 0.032
    forcing: float = 1.0
    phase: float = 0.81
    offset: float = 0.0022
    visc: float = 0.000135
    hyper: float = 0.009
    relax: float = 0.022
    focus: float = 0.0
    pulse: float = 0.0
    oval: float = 0.0
    lobes: float = 0.0
    stop: float = 4.0
    seed: int = 1225
    frames: int = 144
    interval: float = 0.02
    substeps: int = 4
    pairs: int = 4200
    save_flow: int = 0
    preroll: int = 0

    def config(self):
        s = Jet()
        for key in (
            "y0",
            "radius",
            "speed",
            "ratio",
            "swirl",
            "forcing",
            "phase",
            "offset",
            "visc",
            "hyper",
            "relax",
            "stop",
            "focus",
            "pulse",
            "oval",
            "lobes",
        ):
            setattr(s, key, getattr(self, key))
        s.h = 2.0 / self.n
        return s


def dump(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


def write_json(path, body):
    path.write_text(json.dumps(body, indent=2) + "\n")


def provenance(names):
    return {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest() for s in names}


def birth_table(spec):
    # Each source injects the same number of equal-mass, persistent tracers.
    # A scrambled 3D low-discrepancy sequence is mapped to a solid ball.
    # The two halves use different samples, never mirrored positions.
    count = 2 * spec.pairs * spec.frames
    # Preserve full support in both plumes. Splitting even and odd samples
    # of one 3D Sobol sequence can correlate a coordinate with source ID.
    g = torch.quasirandom.SobolEngine(6, scramble=True, seed=spec.seed)
    a, b, c = g.draw(count // 2).to("cuda").reshape(-1, 3).unbind(1)
    direction = (torch.arange(count, device="cuda", dtype=torch.int32) % 2) * 2 - 1
    theta = (2 * torch.pi) * a
    r = c.pow(1.0 / 3.0) * spec.radius * 0.945
    j = 2.0 * b - 1.0
    p = r * torch.sqrt((1.0 - j * j).clamp_min(0))
    xyz = torch.stack(
        (
            p * torch.sin(theta) - direction * spec.offset,
            j * r + direction * spec.y0,
            p * torch.cos(theta),
        ),
        dim=1,
    )
    for sign, half in ((-1, xyz[::2]), (1, xyz[1::2])):
        dy = half[:, 1] - sign * spec.y0
        if dy.min() > -0.8 * spec.radius or dy.max() < 0.8 * spec.radius:
            raise ValueError("Incomplete emitter")
    return xyz


def record(out, s):
    if s.preroll < 0 or s.substeps < 1 or s.stop <= 0 or s.radius <= 0 or s.n < 32:
        raise ValueError("Invalid grid, start or source settings")
    if s.n % 8 or s.pairs % s.substeps or s.frames <= 0:
        raise ValueError("Use multiples of 8 for n and distribute pairs evenly across substeps.")
    if s.interval <= 0 or s.substeps < 1 or s.relax <= 0 or s.pairs <= 0:
        raise ValueError("Invalid integration parameters.")
    out.mkdir(parents=True, exist_ok=False)
    folder = out / "centers"
    folder.mkdir()
    q = s.config()
    shape = (s.n, 5 * s.n // 4, s.n)
    dt = s.interval / s.substeps
    meta = dict(
        study=asdict(s),
        shape=list(shape),
        h=q.h,
        dt=dt,
        torch=torch.__version__,
        warp=wp.__version__,
        gpu=torch.cuda.get_device_name(0),
        source_sha256=provenance(["flow.py", "simulate.py"]),
    )
    write_json(out / "settings.json", meta)
    flow = Mac(shape, q)
    x = birth_table(s)
    born = 2 * s.pairs // s.substeps
    count = 0
    steps = 0
    start = time.perf_counter()
    hbox = torch.tensor(shape, device="cuda") * 0.5 * q.h
    # Advance clear air first. Time zero is the first smoke injection.
    # The jets act continuously throughout both stages.
    for frame in range(-s.preroll, 0):
        for j in range(s.substeps):
            flow.step(x[:0], frame * s.interval + j * dt, dt)
        peak_cfl = flow.u.abs().amax().item() * dt / q.h
        if not 0.0 < peak_cfl < 1.05:
            raise RuntimeError(f"Unstable clear-air jet at frame {frame}")
        if frame % 20 == 0:
            print(f"clear {frame:04d} cfl {peak_cfl:.3f}", flush=True)
    if s.preroll and s.save_flow:
        dump(out / "initial.npz", u=flow.u.cpu().numpy(), h=q.h, time=0.0)
    with (out / "flow.jsonl").open("w") as log:
        for f in range(s.frames):
            for _ in range(s.substeps):
                t = steps * dt
                if t < s.stop:
                    count += born
                flow.step(x[:count], t, dt)
                steps += 1
            pos = x[:count]
            v = flow.at(pos)
            div = flow.div(flow.u) / q.h
            maxspeed = flow.u.abs().max().item()
            cf = maxspeed * dt / q.h
            guard = (hbox - pos.abs().amax(0)).min().item() / q.h
            maxdiv = div.abs().max().item()
            info = dict(
                index=f,
                t=steps * dt,
                count=count,
                margin_cells=guard,
                max_axis_speed=maxspeed,
                cfl=cf,
                div_max=maxdiv,
                div_rms=div.square().mean().sqrt().item(),
                energy=(0.5 * q.h**3) * flow.u.square().sum().item(),
                radius=torch.linalg.vector_norm(pos[:, ::2], dim=1).max().item(),
                central_fraction=(pos[:, 1].abs() < 0.18).float().mean().item(),
            )
            if (
                not np.isfinite(list(info.values())).all()
                or maxdiv > 0.002
                or cf > 1.05
                or guard < 2.5
            ):
                raise RuntimeError(f"Outside integration limits at frame {f}: {info}")
            log.write(json.dumps(info) + "\n")
            log.flush()
            dump(
                folder / f"{f:04}.npz",
                xyz=pos.cpu().numpy(),
                speed=v.norm(dim=1).half().cpu().numpy(),
            )
            if s.save_flow and (f % s.save_flow == 0 or f == s.frames - 1):
                dump(out / f"mac_{f:04}.npz", u=flow.u.cpu().numpy(), h=q.h, time=steps * dt)
            if f % 10 == 0 or f == s.frames - 1:
                print(
                    f"{f:03d} t {info['t']:.3f} N {count} cfl {cf:.3f} div {maxdiv:.3g} r {info['radius']:.3f} center {info['central_fraction']:.2%} in {time.perf_counter()-start:.2f}s",
                    flush=True,
                )
    write_json(
        out / "complete.json",
        dict(
            steps=steps,
            air_steps=s.preroll * s.substeps,
            seconds=time.perf_counter() - start,
            last=info,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    for name, default in asdict(Study()).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = vars(p.parse_args())
    out = args.pop("output")
    s = Study(**args)
    initialize()
    record(out, s)


if __name__ == "__main__":
    main()

"""Render a take from stored 3D positions using gsplat projection and sorting."""
import argparse
import json
import time
from pathlib import Path

from PIL import Image
import gsplat
import numpy as np
import torch

from . import register_take
from .flow import initialize
from .simulate import provenance, write_json
from .optics import camera, shade, raster, develop


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("take")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--angle", type=float, default=-27.0)
    p.add_argument("--arc", type=float, default=50.0)
    p.add_argument("--elevation", type=float, default=5.0)
    p.add_argument("--tilt", type=float, default=0.0)
    p.add_argument("--span", type=float, default=1.94)
    p.add_argument("--distance", type=float, default=4.25)
    p.add_argument("--radius", type=float, default=0.0046)
    p.add_argument("--broadening", type=float, default=0.0014)
    p.add_argument("--extinction", type=float, default=0.27)
    p.add_argument("--light", type=float, default=0.66)
    p.add_argument("--mode", choices=("beauty", "speed"), default="beauty")
    p.add_argument("--background", type=float, default=0.7686)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--freeze", type=int, help="Use a fixed state for a camera orbit.")
    return p.parse_args()


def frame(args, s, f, states):
    w, h = args.width, args.height
    progress = (f - args.start) / max(1, args.camera_end - args.start)
    a = progress * progress * (3 - 2 * progress)
    az = args.angle + a * args.arc
    el = args.elevation + args.tilt * a
    view, K = camera(w, h, az, el, args.span, args.distance)
    xyz = torch.as_tensor(states["xyz"], device="cuda")
    speed = torch.as_tensor(states["speed"], device="cuda", dtype=torch.float32)
    if len(xyz) != len(speed) or xyz.shape[1] != 3:
        raise ValueError("Incorrect smoke state")
    step = torch.arange(len(xyz), device="cuda", dtype=torch.int32) // (
        2 * s["pairs"] // s["substeps"]
    )
    state_index = f if args.freeze is None else args.freeze
    age = (state_index + 1 - step.float() / s["substeps"]) * s["interval"]
    sigma = (args.radius**2 + age * args.broadening**2).sqrt()
    mass = args.extinction * s["interval"] / s["pairs"]
    colors = shade(xyz, mass, args.light, args.mode, speed)
    rgba = raster(xyz, colors, sigma, mass, view, K, w, h)
    im = develop(rgba, args.background)
    stats = dict(
        frame=f,
        state=state_index,
        count=len(xyz),
        az=az,
        el=el,
        opacity_sum=rgba[:, :, 3].sum().item(),
        alpha_max=rgba[:, :, 3].max().item(),
        translucent_fraction=float((rgba[:, :, 3] > 0.05).float().mean()),
    )
    if not np.isfinite(list(stats.values())).all():
        raise ValueError(stats)
    std = None
    if args.compare:
        std = raster(xyz, colors, sigma, mass, view, K, w, h, native=True)
        stats["stock_sum"] = std[:, :, 3].sum().item()
        stats["stock_fraction"] = stats["stock_sum"] / stats["opacity_sum"]
        stats["stock_rgb_mae"] = float(
            np.abs(develop(std, args.background).astype(float) - im).mean()
        )
        std = develop(std, args.background)
    return im, std, stats


@torch.no_grad()
def render(a):
    if Path(a.take).name != a.take or a.take in ("", ".", ".."):
        raise ValueError("Choose a take name")
    src = a.run / "centers"
    s = json.loads((a.run / "settings.json").read_text())["study"]
    if a.end is None:
        a.end = s["frames"] - 1
    if not hasattr(a, "camera_end"):
        a.camera_end = a.end
    if not 0 <= a.start <= a.end < s["frames"]:
        raise ValueError("Invalid source interval")
    if a.freeze is not None and not 0 <= a.freeze < s["frames"]:
        raise ValueError("Invalid snapshot")
    if (
        min(a.width, a.height, a.span, a.radius, a.extinction, a.distance) <= 0
        or a.light < 0
        or not 0.0 <= a.background <= 1.0
    ):
        raise ValueError("Invalid camera, extinction or light settings")
    frames = a.indices or range(a.start, a.end + 1)
    if any(i < a.start or i > a.end for i in frames):
        raise ValueError("Selected frame out of range")
    dst = a.run / "renders" / a.take
    dst.mkdir(exist_ok=True, parents=True)
    params = {k: v for k, v in vars(a).items() if k not in ("run", "indices")}
    params.update(gsplat=gsplat.__version__, code=provenance(["optics.py", "render.py"]))
    register_take(dst, params)
    initialize()
    begin = time.perf_counter()
    frozen = None
    if a.freeze is not None:
        with np.load(src / f"{a.freeze:04}.npz") as state:
            frozen = dict(state)
    for f in frames:
        dest = dst / f"{f:04}.png"
        log = dest.with_suffix(".json")
        if dest.exists() and log.exists():
            continue
        t = time.perf_counter()
        if frozen is None:
            with np.load(src / f"{f:04}.npz") as state:
                pixels, stock, report = frame(a, s, f, state)
        else:
            pixels, stock, report = frame(a, s, f, frozen)
        tmp = dest.with_suffix(".part")
        Image.fromarray(pixels).save(tmp, format="PNG", compress_level=2)
        if stock is not None:
            Image.fromarray(stock).save(dst / f"stock_{f:04}.png")
        report.update(seconds=time.perf_counter() - t)
        write_json(log, report)
        tmp.replace(dest)
        print(report, round(time.perf_counter() - begin, 2), "s", flush=True)


if __name__ == "__main__":
    render(options())

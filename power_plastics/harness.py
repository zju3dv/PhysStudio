"""Run or resume a Power Plastics recording and its rendering stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from physstudio.paths import ROOT
from .records import audit, write

STAGES = ("simulate", "validate", "surface", "render", "encode")


def run(a):
    root = a.output.expanduser().resolve()
    cache = (
        Path(os.environ.get("POWER_PLASTICS_CACHE", ROOT / ".cache/power_plastics"))
        .expanduser()
        .resolve()
    )
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=a.gpu,
        POWER_PLASTICS_CACHE=str(cache),
        POWER_GEOMETRY_CACHE=str(cache),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS=str(a.workers),
    )
    for key, name in [
        ("CUDA_CACHE_PATH", "cuda"),
        ("OPTIX_CACHE_PATH", "optix"),
        ("WARP_CACHE_PATH", "warp"),
    ]:
        os.environ.setdefault(key, str(cache / name))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    sim = root / "simulation"
    frames = root / a.take
    video = root / (a.scene + ".mp4" if a.take == "render" else f"{a.scene}_{a.take}.mp4")
    stages = STAGES if a.stage == "all" else (a.stage,)
    if "simulate" in stages:
        if a.resume and (root / "foam").exists():
            raise ValueError("Resume a simulation before starting surface reconstruction")
        root.mkdir(parents=True, exist_ok=a.resume)
        cmd = [
            sys.executable,
            "-m",
            "power_plastics.simulation",
            a.scene,
            "--output",
            str(sim),
            "--frames",
            str(a.frames),
            "--gpu",
            "0",
        ]
        if a.resume:
            cmd.append("--resume")
        subprocess.run(cmd, check=True)
        write(root / "simulation_command.json", cmd)
        if a.stage == "simulate":
            return
    if "validate" in stages or a.stage == "surface":
        cfg = audit(root, a.scene)
        print("Verified", cfg["frames"], "simulation states", flush=True)
    else:
        from .records import digest

        cfg = json.loads((sim / "config.json").read_text())
        report = json.loads((root / "audit.json").read_text())
        if cfg["name"] != a.scene or report["config"] != digest(sim / "config.json"):
            raise ValueError("Recording does not match the requested shot")
        for i, fingerprint in enumerate(report["frame_sha256"]):
            if fingerprint != digest(sim / "frames" / f"{i:04d}.npz"):
                raise ValueError(f"Recording changed at frame {i}")
    if "surface" in stages:
        from .surface.export import run as surface

        surface(root, cfg, a.workers)
    if "render" in stages:
        from .rendering import cinema

        end = a.end if a.end is not None else cfg["frames"]
        if not 0 <= a.start < end <= cfg["frames"]:
            raise ValueError("Invalid render range")
        if frames.exists() and not a.resume:
            raise FileExistsError("Select another --take or use --resume with identical settings")
        cinema.render(root, cfg, frames, range(a.start, end), a.width, a.samples, cache)
    if "encode" in stages:
        from .rendering.encode import encode

        encode(root, cfg, frames, video)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=("letters", "flush", "palm"), required=True)
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, help="Record a prefix of the 144-frame sequence")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument(
        "--gpu", default="0", help="Physical GPU index, exposed as cuda:0 to the subprocess"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--samples", type=int, help="Override the preset samples per pixel")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, help="Exclusive upper endpoint for --stage render")
    p.add_argument("--take", default="render", help="Directory name for a distinct render")
    p.add_argument("--resume", action="store_true", help="Continue a matching simulation or render")
    a = p.parse_args()
    if a.frames is not None and (a.stage not in ("simulate", "all") or not 1 <= a.frames <= 144):
        p.error("--frames sets 1 to 144 frames for simulate or all")
    if (a.start or a.end is not None) and a.stage != "render":
        p.error("Use --start and --end with --stage render")
    if a.resume and a.stage not in ("simulate", "render"):
        p.error("Resume only with --stage simulate or --stage render")
    if not a.take.replace("_", "").replace("-", "").isalnum() or a.take in (
        "simulation",
        "foam",
        "water",
    ):
        p.error("Choose a new directory name for --take")
    if a.width < 32 or a.width % 32 or a.workers < 1 or (a.samples is not None and a.samples < 1):
        p.error("Use a positive multiple of 32 for width and positive worker and sample counts")
    a.frames = a.frames or 144
    run(a)


if __name__ == "__main__":
    main()

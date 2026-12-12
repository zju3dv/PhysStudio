"""Record one or more shots and replay the saved simulation in Blender."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import HERE, PRESETS, validate

STAGES = ("prepare", "simulate", "surface", "render", "encode")


def recording(root, case, frames=None):
    folder = root / "replay" / case
    from .fetch import digest

    meta = json.loads((folder / "config.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    if (
        done["config_sha256"] != digest(folder / "config.json")
        or done["last"] != meta["last"]
        or meta["config"]["name"] != case
    ):
        raise ValueError("The recording is incomplete or its settings have changed")
    if frames is not None and frames != meta["film_frames"]:
        raise ValueError("Use the saved frame count when replaying a recording")
    return meta


def render(root, case, meta, a):
    spec = PRESETS[case]
    count = meta["film_frames"]
    indices = a.indices or list(range(a.start, count, a.stride))
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(i < 0 or i >= count for i in indices)
    ):
        raise ValueError(f"Select distinct indices between 0 and {count-1}")
    numbers = [meta["film_first"] + i for i in indices]
    for i in numbers:
        frame = root / "mesh" / "main" / case / "frames" / f"{i:04d}.npz"
        if not frame.is_file():
            raise FileNotFoundError(f"Missing {frame}. Run the surface stage first.")
    out = root / "renders" / a.take / case
    look = out / "look.json"
    saved = json.loads(look.read_text()) if look.exists() else {}
    samples = a.samples or saved.get("samples", spec["samples"])
    width = a.width or saved.get("width", 1920)
    engine = a.engine or saved.get("engine", "OPTIX")
    env = os.environ.copy()
    for key, directory in (
        ("OPTIX_CACHE_PATH", "optix"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("XDG_CACHE_HOME", "xdg"),
    ):
        folder = root / ".cache" / directory
        folder.mkdir(exist_ok=True, parents=True)
        env[key] = str(folder)
    env["TMPDIR"] = str(root / "build")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = str(a.threads)
    cmd = [
        a.blender,
        "-b",
        "-t",
        str(a.threads),
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(HERE / "studio.py"),
        "--",
        case,
        "--root",
        str(root),
        "--take",
        a.take,
        "--engine",
        engine,
        "--width",
        str(width),
        "--samples",
        str(samples),
        "--threshold",
        str(spec["threshold"]),
        "--frames",
        *map(str, numbers),
    ]
    subprocess.run(cmd, check=True, env=env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=PRESETS, nargs="+", default=list(PRESETS))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["all", *STAGES], default="all")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue interrupted simulation from the last full checkpoint",
    )
    p.add_argument("--gpu", default="0")
    p.add_argument("--width", type=int)
    p.add_argument(
        "--frames", type=int, help="Keep the first N frames of the shot at the original timestep"
    )
    p.add_argument("--threads", type=int, default=5, help="Native surface and Blender CPU threads")
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--engine", choices=["OPTIX", "CUDA", "CPU"], help="Cycles device backend")
    p.add_argument("--samples", type=int, help="Maximum Cycles samples per pixel")
    p.add_argument("--take", default="main")
    p.add_argument(
        "--indices", nargs="+", type=int, help="Zero-based shot indices for a partial render"
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    if not __debug__:
        p.error("Run without -O to keep simulation and surface checks enabled")
    try:
        for case in a.scene:
            validate(case, a.frames, a.width, a.gpu)
    except ValueError as e:
        p.error(str(e))
    if len(set(a.scene)) != len(a.scene):
        p.error("Specify each scene only once")
    if a.take in ("", ".", "..") or Path(a.take).name != a.take:
        p.error("Choose a single folder name for the take")
    if a.start < 0 or a.stride < 1 or (a.indices and (a.start or a.stride != 1)):
        p.error("Use --indices or a valid --start and --stride")
    if (a.indices or a.start or a.stride != 1) and a.stage != "render":
        p.error("Frame selection requires --stage render")
    if a.threads < 1 or (a.samples is not None and a.samples < 1):
        p.error("Use positive thread and sample counts")
    if a.resume and a.stage != "simulate":
        p.error("Use --stage simulate with --resume")
    root = a.output.expanduser().resolve()
    if a.stage == "all" and root.exists():
        p.error("Use a fresh output for a new recording or choose a stage")
    if a.stage in ("all", "render") and not shutil.which(a.blender):
        p.error("Put Blender on PATH or set BLENDER to its executable")
    if a.stage in ("all", "encode") and not all(shutil.which(cmd) for cmd in ["ffmpeg", "ffprobe"]):
        p.error("Install FFmpeg with libx264 and ffprobe")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=a.gpu, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS="1"
    )
    os.environ.setdefault("WARP_CACHE_PATH", str(root / ".cache" / "warp"))
    for stage in STAGES if a.stage == "all" else [a.stage]:
        for case in a.scene:
            print(stage, case, flush=True)
            if stage == "prepare":
                from .prepare import prepare

                prepare(root, case)
            elif stage == "simulate":
                from .simulate import simulate

                simulate(root, case, a.frames, a.resume)
            else:
                meta = recording(root, case, a.frames)
                if stage == "surface":
                    from .surface import reconstruct

                    reconstruct(case, root, meta)
                elif stage == "render":
                    render(root, case, meta, a)
                elif stage == "encode":
                    from .deliver import encode

                    encode(root, case, a.take, meta)
        if stage == "encode":
            from .deliver import overview

            overview(root, a.scene, a.take)


if __name__ == "__main__":
    main()

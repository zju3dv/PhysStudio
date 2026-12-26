"""Solve, validate, render and encode a computer cleaning study."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import PRESETS, validate_options

HERE = Path(__file__).resolve().parent


def simulate(scene, cache):
    folder = HERE / ("vacuum" if scene == "vacuum" else "keyboard")
    args = [scene, cache] if scene == "vacuum" else [cache, scene]
    subprocess.run([sys.executable, folder / "simulate.py", *args], check=True)
    subprocess.run([sys.executable, folder / "validate.py", cache, scene], check=True)


def render(scene, cache, frames, width, settings):
    blender = os.environ.get("BLENDER_BIN") or shutil.which("blender")
    if not blender:
        raise RuntimeError("Set BLENDER_BIN to the Blender executable")
    samples = str(settings["samples"])
    if scene == "vacuum":
        script = HERE / "vacuum" / "render.py"
        args = [scene, cache, "0", str(frames), str(width), samples]
    else:
        script = HERE / "keyboard" / "render.py"
        indices = ",".join(map(str, range(frames)))
        args = [cache, cache.parent / "frames", scene, str(width), samples, indices]
    subprocess.run([
        blender, "-b", "--factory-startup", "-t", "6", "--python-exit-code", "1",
        "-P", script, "--", *args
    ], check=True)


def encode(scene, root, frames, settings):
    pattern = "%04d.png" if scene == "vacuum" else scene + "_%03d.jpg"
    images = root / "frames"
    if not all((images / (pattern % i)).is_file() for i in range(frames)):
        raise ValueError("Render all requested frames before encoding")
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-framerate", str(settings["fps"]),
        "-i", images / pattern, "-frames:v", str(frames), "-c:v", "libx264",
        "-preset", "fast", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags",
        "+faststart", root / f"{scene}.mp4"
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=PRESETS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--stage", choices=("all", "simulate", "render", "encode"), default="all")
    args = parser.parse_args()
    scene = args.scene
    validate_options(scene, args.frames, args.width, args.gpu)
    settings = PRESETS[scene]
    frames = args.frames or settings["frames"]
    width = args.width or settings["width"]
    root = args.output.expanduser().resolve()
    cache = root / scene
    os.environ["PHYSSTUDIO_DEVICE"] = "cpu" if args.gpu == "cpu" else "cuda:0"
    if args.gpu != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.stage in ("all", "simulate"):
        root.mkdir(parents=True, exist_ok=False)
        simulate(scene, cache)
    if args.stage in ("all", "render"):
        if (root / "frames").exists():
            raise FileExistsError("Choose a run without previously rendered frames")
        render(scene, cache, frames, width, settings)
        metadata = dict(scene=scene, **settings, rendered_frames=frames, rendered_width=width)
        (root / "render.json").write_text(json.dumps(metadata, indent=2))
    if args.stage in ("all", "encode"):
        encode(scene, root, frames, settings)


if __name__ == "__main__":
    main()

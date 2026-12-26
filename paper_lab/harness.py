"""Solve, validate, render and encode a paper study."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import PRESETS, validate_options

HERE = Path(__file__).resolve().parent


def simulate(scene, cache):
    subprocess.run([sys.executable, HERE / f"{scene}_solve.py", cache], check=True)
    subprocess.run([sys.executable, HERE / "validate.py", scene, cache], check=True)


def render(scene, cache, frames, width, settings):
    subprocess.run([
        sys.executable, HERE / f"{scene}_render.py", cache, cache.parent / "frames",
        str(width), str(frames), str(settings["samples"]), str(settings["rays"])
    ], check=True)


def encode(scene, root, frames, settings):
    pattern = "%04d.png"
    images = root / "frames"
    if not all((images / (pattern % i)).is_file() for i in range(frames)):
        raise ValueError("Render all requested frames before encoding")
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-framerate", str(settings["fps"]),
        "-i", images / pattern, "-frames:v", str(frames), "-c:v", "libx264",
        "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags",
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

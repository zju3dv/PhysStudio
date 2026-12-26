"""Solve and audit a full recording, render a prefix, then encode and verify it."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import PRESETS, validate_options

HERE = Path(__file__).resolve().parent


def run(*cmd, env):
    subprocess.run([str(part) for part in cmd], check=True, env=env)


def produce(scene, root, frames, width, preset, env, blender):
    source = HERE / ("robot" if scene == "robot" else "hands")
    data = root / scene
    data.mkdir()
    run(sys.executable, source / "solve.py", scene, data, env=env)
    run(sys.executable, source / "verify.py", scene, data, env=env)
    env.pop("STILLS", None)
    run(blender, "-b", "--factory-startup", "-t", 6, "--python-exit-code", 1,
        "-P", source / "render.py", "--", scene, data, 0, frames, width,
        preset["samples"], env=env)
    return data / "frames"


def encode(images, target, frames, width, fps, env):
    for i in range(frames):
        if not (images / f"{i:04d}.png").is_file():
            raise RuntimeError(f"Missing frame {i}")
    run("ffmpeg", "-nostdin", "-v", "error", "-n", "-framerate", fps,
        "-start_number", 0, "-i", images / "%04d.png", "-frames:v", frames,
        "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264",
        "-crf", 15, "-preset", "fast", "-movflags", "+faststart", target, env=env)
    report = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,pix_fmt,r_frame_rate,nb_read_frames",
        "-of", "json", str(target)], env=env))
    stream = report["streams"][0]
    expected = dict(width=width, height=width, codec_name="h264", pix_fmt="yuv420p",
                    r_frame_rate=f"{fps}/1", nb_read_frames=str(frames))
    if any(stream.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Unexpected movie properties {stream}")
    run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", target,
        "-f", "null", "-", env=env)
    (target.parent / "inspection.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=PRESETS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--frames", type=int, help="Number of frames to render from the start")
    parser.add_argument("--width", type=int)
    args = parser.parse_args()
    try:
        validate_options(args.scene, args.frames, args.width, args.gpu)
    except ValueError as exc:
        parser.error(str(exc))
    if os.environ.get("PHYSSTUDIO_CPU") == "1":
        parser.error("Cube Manipulation requires CUDA and Cycles OptiX. Unset PHYSSTUDIO_CPU.")
    preset = PRESETS[args.scene]
    frames, width = args.frames or preset["frames"], args.width or preset["width"]
    root = args.output.expanduser().resolve()
    blender = os.environ.get("BLENDER_BIN") or "blender"
    for program in [blender, "ffmpeg", "ffprobe"]:
        if not shutil.which(program):
            parser.error(f"Missing executable {program}. Set BLENDER_BIN for Blender.")
    if root.exists():
        parser.error(f"Choose a new output directory. {root} already exists.")
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, WARP_CACHE_PATH=str(root / ".warp"),
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    images = produce(args.scene, root, frames, width, preset, env, blender)
    target = root / f"{args.scene}.mp4"
    encode(images, target, frames, width, preset["fps"], env)
    print(target)


if __name__ == "__main__":
    main()

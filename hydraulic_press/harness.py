"""Run the whole press workflow or one stage with the same saved trajectory."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from physstudio.paths import data_path

from . import validate_options
from .cases import PRESETS
from .validate import audit


def prepare(scene, root):
    if scene == "porcelain":
        from .glaze import generate

        generate(root / "glaze.png")
    elif scene == "can":
        override = data_path("hydraulic_press", "wrap.png")
        artwork = (
            override if override.is_file() else Path(__file__).with_name("wrap.png")
        )
        shutil.copyfile(artwork, root / "wrap.png")


def render(scene, root, frames, width):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        raise RuntimeError("Set BLENDER to a Blender 4.2 executable with OptiX support")
    target = root / "frames"
    if target.exists():
        raise FileExistsError("Choose a run without previously rendered frames")
    prepare(scene, root)
    subprocess.run(
        [
            blender,
            "-b",
            "--factory-startup",
            "-t",
            "6",
            "--python-exit-code",
            "1",
            "-P",
            str(Path(__file__).with_name("render.py")),
            "--",
            str(root),
            str(target),
            str(width),
            "24",
            scene,
            str(frames),
        ],
        check=True,
    )


def encode(scene, root, frames):
    source = root / "frames" / scene
    if not all((source / f"{i:04d}.png").is_file() for i in range(frames)):
        raise ValueError("Render all recorded frames before encoding")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-framerate",
        "30",
        "-i",
        str(source / "%04d.png"),
    ]
    if frames == 180:
        from .sound import generate

        generate(root / scene, root / "press.wav")
        cmd += ["-i", str(root / "press.wav"), "-c:a", "aac", "-b:a", "192k"]
    subprocess.run(
        cmd
        + [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "19",
            "-vf",
            "scale=out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-movflags",
            "+faststart",
            str(root / f"{scene}.mp4"),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=PRESETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument(
        "--stage", choices=("all", "simulate", "render", "encode"), default="all"
    )
    args = parser.parse_args()
    scene = args.scene
    root = args.output.expanduser().resolve()
    validate_options(scene, args.frames, args.width, args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.stage in ("all", "simulate"):
        root.mkdir(parents=True, exist_ok=False)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "hydraulic_press.cases",
                scene,
                str(root / scene),
                "--frames",
                str(args.frames or 180),
            ],
            check=True,
        )
    config = json.loads((root / scene / "config.json").read_text())
    frames = config["frames"]
    if config["name"] != scene or args.frames not in (None, frames):
        parser.error("Requested scene or duration differs from the recording")
    audit(root / scene)
    if args.stage in ("all", "render"):
        render(scene, root, frames, args.width)
    if args.stage in ("all", "encode"):
        encode(scene, root, frames)


if __name__ == "__main__":
    main()

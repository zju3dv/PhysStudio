"""Simulate a NeDO scene, check its saved geometry, render and encode it."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from . import PRESETS, validate_options

HERE = Path(__file__).resolve().parent
STAGES = ("simulate", "validate", "render", "encode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=PRESETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    case = args.scene
    validate_options(case, args.frames, args.width, args.gpu)
    preset = PRESETS[case]
    root = args.output.expanduser().resolve()
    stages = STAGES if args.stage == "all" else (args.stage,)
    count = args.frames or preset["frames"]
    if "simulate" not in stages and not args.dry_run:
        record = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        count = args.frames or record["frames"]
        validate_options(case, count, args.width, args.gpu)
        if record["case"] != case or count > record["frames"]:
            raise ValueError(
                "Requested scene or range does not match the saved simulation"
            )

    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        NEDO_FRAMES=str(count),
        PYTHONDONTWRITEBYTECODE="1",
    )
    for key in ("STILLS", "PILLOW_ASSET_PREVIEW", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    python = env.get("NEDO_PYTHON") or sys.executable
    blender = [
        env.get("BLENDER_BIN") or env.get("BLENDER") or "blender",
        "-b",
        "--factory-startup",
        "-t",
        "6",
        "--python-exit-code",
        "1",
        "-P",
    ]
    frames = root / "frames"
    commands = {
        "simulate": [python, "-u", HERE / "simulate.py", case, root],
        "validate": [python, HERE / "check_take.py", root],
        "render": [
            *blender,
            HERE / "render.py",
            "--",
            case,
            root,
            0,
            count,
            args.width,
            preset["samples"],
        ],
        "encode": [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-framerate",
            preset["fps"],
            "-i",
            frames / "%04d.png",
            "-frames:v",
            count,
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-movflags",
            "+faststart",
            root / f"{case}.mp4",
        ],
    }
    if not args.dry_run:
        for stage in stages:
            executable = commands[stage][0]
            if not shutil.which(executable):
                parser.error(f"{stage} requires an executable at {executable}")
        if "simulate" in stages:
            if not env.get("NEDO_ROOT"):
                parser.error("Set NEDO_ROOT to your external NeDO Standalone checkout")
            checkout = Path(env["NEDO_ROOT"]).expanduser().resolve()
            for required in (
                "nedo/solver/solver.py",
                "config.yaml",
                "checkpoints/2026-12-05.pt",
            ):
                if not (checkout / required).is_file():
                    parser.error(f"Missing NeDO dependency at {checkout / required}")
            root.mkdir(parents=True, exist_ok=False)
        if "render" in stages and frames.exists():
            parser.error("This output already has a frames directory")
    print(f"CUDA_VISIBLE_DEVICES={args.gpu} NEDO_FRAMES={count}", flush=True)
    for stage in stages:
        command = list(map(str, commands[stage]))
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        if stage == "encode" and not all(
            (frames / f"{i:04d}.png").is_file() for i in range(count)
        ):
            parser.error("Render the full requested frame range before encoding")
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()

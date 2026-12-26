"""Run a complete GPU solve and audit, then render and encode its requested prefix."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(*cmd, env):
    subprocess.run([str(part) for part in cmd], check=True, env=env)


def stage(package, preset, folder):
    """Restore the original script names for scene-local imports and provenance."""
    source = folder / "source"
    source.mkdir(parents=True)
    for script, packaged in preset["scripts"].items():
        shutil.copyfile(package / "engines" / packaged, source / script)
    return source


def audit(preset, folder, env, *, recorded=False):
    source = folder / "source"
    args = preset["audit"]
    if not recorded and args["script"] == "audit.py" and not (folder / "states.npz").is_file():
        raise RuntimeError("Missing membrane states")
    extra = args["recorded"] if recorded else args["full"]
    run(sys.executable, source / args["script"], folder, *extra, env=env)


def audit_reference(package, presets):
    """Validate archived measurements with the exact scripts for each scene."""
    references = package / "references"
    records = json.loads((references / "production.json").read_text())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    with tempfile.TemporaryDirectory() as name:
        for scene, preset in presets.items():
            folder = Path(name) / scene
            source = stage(package, preset, folder)
            record = records[scene]
            for key in ("samples", "frames", "fps", "width"):
                if preset[key] != record[key]:
                    raise ValueError(f"{scene} has a different {key}")
            for script, sha in record["scripts_sha256"].items():
                if hashlib.sha256((source / script).read_bytes()).hexdigest() != sha:
                    raise ValueError(f"Changed script {scene}/{script}")
            for file, sha in record["metrics_sha256"].items():
                data = references / file
                if hashlib.sha256(data.read_bytes()).hexdigest() != sha:
                    raise ValueError(f"Changed reference {file}")
                if json.loads(data.read_text())["scene"] != scene:
                    raise ValueError(f"Scene mismatch in {file}")
                shutil.copyfile(data, folder / "metrics.json")
                print(f"Checking {file}", flush=True)
                audit(preset, folder, env, recorded=True)


def solve_and_check(package, preset, scene, data, env):
    """Return the matching renderer, staging scripts with local imports if needed."""
    if "scripts" in preset:
        source = stage(package, preset, data)
        run(sys.executable, source / "solve.py", scene, data, env=env)
        audit(preset, data, env)
        return source / "render.py"

    solver = package / preset["solve"]
    run(sys.executable, solver, scene, data, env=env)
    metrics = json.loads((data / "metrics.json").read_text())
    if (metrics["scene"], metrics["frames"], metrics["fps"]) != (
            scene, preset["frames"], preset["fps"]):
        raise RuntimeError("The solver returned an unexpected scene or time base")
    hashes = ("solver_sha256", "solve_sha256", "source_sha256", "sha256")
    digest = hashlib.sha256(solver.read_bytes()).hexdigest()
    if not any(metrics.get(k) == digest for k in hashes):
        raise RuntimeError(f"Solver digest mismatch for {scene}")
    run(sys.executable, package / preset["verify"], data, env=env)
    return package / preset["render"]


def produce(package, scene, root, frames, width, preset, env, blender):
    """Only the renderer takes a frame range. All checks use the complete trajectory."""
    data = root / scene
    data.mkdir()
    renderer = solve_and_check(package, preset, scene, data, env)
    images = data / "frames"
    images.mkdir(exist_ok=True)
    run(blender, "-b", "-t", 5, "--factory-startup", "--python-exit-code", 1,
        "-P", renderer, "--", scene, data, 0, frames, width,
        preset["samples"], env=env)
    return images


def encode(images, target, frames, width, fps, env):
    """Encode silent RGB frames and inspect both stream metadata and decoding."""
    for i in range(frames):
        if not (images / f"{i:04d}.png").is_file():
            raise RuntimeError(f"Missing frame {i}")
    run("ffmpeg", "-nostdin", "-v", "error", "-n", "-framerate", fps,
        "-start_number", 0, "-i", images / "%04d.png", "-frames:v", frames, "-an",
        "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264",
        "-crf", 21, "-preset", "slow", "-movflags", "+faststart", target, env=env)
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
    (target.parent / "inspection.json").write_text(json.dumps(report, indent=2) + "\n")


def main(package, presets, validate_options):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=presets)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--gpu", default="0", help="Single CUDA device index or UUID")
    parser.add_argument("--frames", type=int, help="Render this many frames from the start")
    parser.add_argument("--width", type=int, help="Even square image width in pixels")
    args = parser.parse_args()
    try:
        validate_options(args.scene, args.frames, args.width, args.gpu)
    except ValueError as exc:
        parser.error(str(exc))
    root = args.output.expanduser().resolve()
    if os.environ.get("PHYSSTUDIO_CPU") == "1":
        parser.error("These presets require CUDA and Cycles OptiX. Unset PHYSSTUDIO_CPU.")
    if root.exists():
        parser.error(f"Choose a fresh output directory: {root}")
    blender = os.environ.get("BLENDER_BIN") or "blender"
    for program in [blender, "ffmpeg", "ffprobe"]:
        if not shutil.which(program):
            parser.error(f"Missing executable {program}. Set BLENDER_BIN for Blender.")
    preset = presets[args.scene]
    frames = args.frames or preset["frames"]
    width = args.width or preset["width"]
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, WARP_CACHE_PATH=str(root / ".warp"),
               PYTHONDONTWRITEBYTECODE="1")
    # STILLS overrides the contiguous range. Several solvers use Python assertions.
    env.pop("STILLS", None)
    env.pop("PYTHONOPTIMIZE", None)
    images = produce(package, args.scene, root, frames, width, preset, env, blender)
    target = root / f"{args.scene}.mp4"
    encode(images, target, frames, width, preset["fps"], env)
    print(target)

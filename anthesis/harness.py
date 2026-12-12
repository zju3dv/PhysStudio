"""Run the three presets, or select one stage of a saved run."""
import argparse, os, subprocess, json, hashlib, shutil
from pathlib import Path
from physstudio.paths import ROOT as PROJECT
from .model import DEFAULT_STEPS, PRESETS
from .deliver import encode, gallery
from .audit import check

ROOT = Path(__file__).resolve().parent
STAGES = ("simulate", "audit", "maps", "render", "encode", "gallery")


def build_maps(path):
    from . import textures, backdrop

    path.mkdir(parents=True, exist_ok=True)
    stamp = path / "source.json"
    spec = {
        n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
        for n in ["textures.py", "backdrop.py"]
    }
    if stamp.is_file():
        if json.loads(stamp.read_text()) != spec:
            raise ValueError("Texture generator changed")
        expected = {k + ext for k in [*PRESETS, "bract", "leaf"] for ext in [".png", "_h.png"]} | {
            k + "_studio.png" for k in PRESETS
        }
        if expected == {p.name for p in path.glob("*.png")}:
            return
    textures.generate(path)
    backdrop.generate(path)
    stamp.write_text(json.dumps(spec, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--scene", "--case", dest="case", nargs="+", choices=PRESETS, default=list(PRESETS)
    )
    p.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Transport steps over the entire growth interval (minimum 6144)",
    )
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--gpu", default="0", help="GPU index or cpu")
    p.add_argument("--frames", type=int, default=168)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--water", type=float, default=1.0)
    p.add_argument("--stiffness", type=float, default=1.0)
    p.add_argument("--seed", type=int)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--take", default="main")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    if not __debug__:
        p.error("Run without -O to keep checks enabled")
    if len(set(a.case)) != len(a.case):
        p.error("Each preset may occur once")
    if a.width % 32 or a.width < 64 or a.samples <= 0:
        p.error("Choose a width divisible by 32 and at least 64, and positive samples")
    if a.steps < DEFAULT_STEPS or not 2 <= a.frames <= a.steps + 1:
        p.error("Use at least 6144 steps and between 2 and steps + 1 frames")
    if a.seed is not None and a.seed < 0:
        p.error("Use a nonnegative seed")
    if not 0 <= a.water <= 1 or not 0.4 <= a.stiffness <= 10:
        p.error("Use water in [0,1] and stiffness in [0.4,10]")
    if a.take in ("", ".", "..") or Path(a.take).name != a.take:
        p.error("Invalid take name")
    if a.stride < 1 or a.start < 0 or ((a.start or a.stride != 1) and a.stage != "render"):
        p.error("Use a valid frame shard with --stage render")
    root = a.output.expanduser().resolve()
    if a.stage == "all" and root.exists():
        p.error("Choose a fresh output, or use --stage for replay")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.environ.setdefault("WARP_CACHE_PATH", str(PROJECT / ".cache" / "warp"))
    if a.gpu != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    device = "cpu" if a.gpu == "cpu" else "cuda:0"
    maps = root / "materials"
    film = root / "films" / a.take
    video = root / "videos" / a.take
    for stage in STAGES if a.stage == "all" else (a.stage,):
        if stage == "simulate":
            import warp as wp
            from .simulate import run

            wp.init()
        elif stage == "maps":
            build_maps(maps)
            continue
        elif stage == "gallery":
            gallery(video, a.case)
            continue
        for k in a.case:
            sim = root / "states" / k
            if stage == "simulate":
                c = dict(
                    PRESETS[k], case=k, water=a.water, stiffness=a.stiffness, total_steps=a.steps
                )
                if a.seed is not None:
                    c["seed"] = a.seed
                run(c, sim, a.frames, device)
            elif stage == "audit":
                r = check(sim)
                if min(r["margin_lbrt"]) < 0:
                    print("Warning: head leaves the camera frame")
                (sim / "camera_audit.json").write_text(json.dumps(r, indent=2))
            elif stage == "render":
                if not shutil.which(a.blender):
                    p.error("Provide --blender or set BLENDER")
                build_maps(maps)
                cmd = [
                    a.blender,
                    "-b",
                    "-t",
                    4,
                    "--factory-startup",
                    "--python-exit-code",
                    1,
                    "-P",
                    ROOT / "studio.py",
                    "--",
                    sim,
                    film / k,
                    "--maps",
                    maps,
                    "--width",
                    a.width,
                    "--samples",
                    a.samples,
                    "--start",
                    a.start,
                    "--stride",
                    a.stride,
                    "--device",
                    "CPU" if device == "cpu" else "OPTIX",
                ]
                subprocess.run(list(map(str, cmd)), check=True)
            elif stage == "encode":
                encode(film / k, video, k)


if __name__ == "__main__":
    main()

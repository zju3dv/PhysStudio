"""Simulate, audit, render and encode the three Dynamic Duo studies."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from physstudio.paths import ROOT
from .records import audit_sim, digest, ff

SOURCE = Path(__file__).resolve().parent
PRESETS = json.loads((SOURCE / "presets.json").read_text())
SHOTS = {
    "macro": ("mid", 64),
    "lanes": ("high", 52),
    "sand": ("sand", 48),
    "track": ("boat", 64),
    "tank": ("boat", 64),
}
STAGES = ("simulate", "cache", "validate", "render", "encode")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def module(name, *args):
    subprocess.run([sys.executable, "-m", "dynamic_duo." + name, *map(str, args)], check=True)


def settings(scene, name, frames):
    from . import bearing, scenes

    c = bearing.settings() if scene == "boat" else scenes.settings(scene)
    c.update(PRESETS[scene])
    if scene == "honey":
        c["mu"] = PRESETS["friction"][name]
    c.update(timeline_steps=c["steps"], timeline_frames=c["frames"], frames=frames)
    c["steps"] = int(scenes.schedule(c)[-1])
    return scenes.finalize(c)


def simulate(root, scene, names, frames):
    import warp as wp
    from . import simulate_bearing
    from .simulate import run

    wp.init()
    device = "cuda:0"
    os.environ["DUO_CUDA_PCG"] = "0" if scene == "boat" else "1"
    os.environ.setdefault("DUO_ARCH", f"sm_{wp.get_device(device).arch}")
    solver = simulate_bearing.simulate if scene == "boat" else run
    for name in names:
        sim = root / name
        c = settings(scene, name, frames)
        resume = sim.exists()
        if resume:
            saved = json.loads((sim / "config.json").read_text())
            if any(saved[k] != v for k, v in c.items()):
                raise ValueError(f"Settings changed for {sim}")
            if (sim / "complete.json").exists():
                continue
            if saved.get("pcg_arch", os.environ["DUO_ARCH"]) != os.environ["DUO_ARCH"]:
                raise ValueError("Use the same CUDA target when resuming a solve")
            c = saved
        solver(c, sim, device, resume=resume)


def cache(root, names):
    for name in names:
        if name == "sand":
            module("sand_samples", root / name, root / "samples", "--workers", 3)
        else:
            module("surface", root / name, root / ("mesh_" + name))


def validate(root, names, frames):
    from . import fem_audit

    reports = {}
    for name in names:
        sim = root / name
        report = audit_sim(sim, range(frames))
        reports[name] = report
        c = report["cfg"]
        assert c["frames"] == frames and not report["tolerance_misses"]
        if name == "boat":
            from . import bearing, bearing_checks, simulate_bearing

            report["clearances"] = bearing_checks.check_frames(c, bearing.geometry(c), sim)
            if not (sim / "bearing_audit.json").exists():
                simulate_bearing.audit(sim)
            continue
        shell = fem_audit.audit(sim)
        assert not shell["transverse_crossings_by_frame"]
        report["shell"] = shell
        if name == "sand":
            if frames == c["timeline_frames"]:
                from .sand_audit import audit

                result = audit(sim)
                save(sim / "sand_audit.json", result)
                assert (
                    all(v["grains"] for v in result["per_vent"])
                    and result["edge_crossings"]["after_release"]
                )
        else:
            from .honey_audit import read

            shift = {"high": -0.246, "mid": 0.0, "low": 0.246}[name]
            result = read(sim, shift, root / ("mesh_" + name))
            save(sim / "honey_audit.json", result)
            assert min(result["min_screen_margin_lbrt"]) > 0.02
    save(root / "validation.json", reports)


def render(root, film, shot, args):
    name, spp = SHOTS[shot]
    extra = ["--surface", root / ("mesh_" + name)]
    if shot == "lanes":
        extra += [
            "--lanes",
            root / "mid",
            root / "low",
            "--lane-surfaces",
            root / "mesh_mid",
            root / "mesh_low",
        ]
    elif shot == "macro":
        extra += ["--honey-shot", "chintz"]
    elif shot == "sand":
        extra = [
            "--samples",
            root / "samples",
            "--sample-scale",
            0.80,
            "--radius-scale",
            1.1,
            "--sand-shot",
            "flow",
            "--sand-shutter-ms",
            6.2,
            "--sand-width",
            1.08,
            "--sand-yaw",
            -8,
        ]
    else:
        extra += ["--boat-shot", shot]
        if shot == "track":
            extra += ["--boat-return"]
    cmd = [
        args.blender,
        "-b",
        "-t",
        4,
        "--factory-startup",
        "--python-exit-code",
        1,
        "-P",
        SOURCE / "render.py",
        "--",
        root / name,
        film / shot,
        "--art",
        root / "art",
        "--width",
        args.width,
        "--spp",
        args.samples or spp,
        *extra,
    ]
    subprocess.run(list(map(str, cmd)), check=True)


def encode(film, shots, scene, count, width):
    dest = film / (scene + ".mp4")
    tmp = dest.with_suffix(".tmp.mp4")
    inputs = []
    for shot in shots:
        paths = sorted((film / shot).glob("????.png"))
        if paths != [film / shot / f"{i:04d}.png" for i in range(count)]:
            raise ValueError(f"Incomplete frame sequence for {shot}")
        inputs += ["-framerate", 24, "-i", film / shot / "%04d.png"]
    convert = "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p"
    filters = (
        ["-vf", convert]
        if len(shots) == 1
        else ["-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0," + convert]
    )
    ff(
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-y",
        *inputs,
        *filters,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        19,
        "-threads",
        6,
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        tmp,
    )
    info = json.loads(
        ff("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", tmp)
    )["streams"][0]
    assert int(info["nb_frames"]) == count * len(shots) and info["r_frame_rate"] == "24/1"
    assert (info["width"], info["height"]) == (width, width * 9 // 16)
    ff("ffmpeg", "-v", "error", "-xerror", "-i", tmp, "-f", "null", "-")
    tmp.replace(dest)
    save(film / "video.json", dict(sha256=digest(dest), stream=info, shots=shots))
    print(dest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=["honey", "sand", "boat"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument(
        "--frames", type=int, help="Number of samples per shot from the original timeline"
    )
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--samples", type=int, help="Override the Cycles sample limit for all shots")
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--full-tank", action="store_true", help="Render the alternative boat camera")
    p.add_argument(
        "--take",
        default="main",
        help="New render subdirectory for a different camera or resolution",
    )
    p.add_argument("--stage", choices=["all", *STAGES], default="all")
    p.add_argument(
        "--resume", action="store_true", help="Continue a previously started simulation or pipeline"
    )
    a = p.parse_args()
    scene = a.scene
    if not __debug__:
        p.error("Run without -O to enable the numerical checks")
    if a.width < 32 or a.width % 32 or (a.samples is not None and a.samples < 1):
        p.error("Use a positive multiple of 32 for width and a positive sample limit")
    if a.full_tank and scene != "boat":
        p.error("--full-tank applies only to the boat")
    if a.take in ("", ".", "..") or Path(a.take).name != a.take:
        p.error("Choose a single subdirectory name for --take")
    root = a.output.expanduser().resolve()
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(a.gpu), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    os.environ.setdefault("DUO_CACHE", str(ROOT / ".cache" / "dynamic_duo"))
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache" / "warp"))
    stages = STAGES if a.stage == "all" else [a.stage]
    record = root / "job.json"
    limit = PRESETS[scene]["frames"]
    if record.exists():
        if "simulate" in stages and not a.resume:
            p.error("Choose a fresh output directory or specify --resume")
        job = json.loads(record.read_text())
        if a.frames is None:
            a.frames = job["frames"]
    elif a.frames is None:
        a.frames = limit
    if not 2 <= a.frames <= limit:
        p.error(f"Choose 2 to {limit} samples per shot")
    names = list(PRESETS["friction"]) if scene == "honey" else [scene]
    configs = {key: settings(scene, key, a.frames) for key in names}
    spec = dict(scene=scene, frames=a.frames, configs=configs)
    if record.exists():
        if job != spec:
            p.error("Scene or settings differ from the recorded run")
    else:
        if "simulate" not in stages or a.resume:
            p.error("Run the simulation first")
        root.mkdir(parents=True, exist_ok=False)
        save(record, spec)
    if "simulate" in stages:
        simulate(root, scene, names, a.frames)
    if "cache" in stages:
        cache(root, names)
    if "validate" in stages:
        validate(root, names, a.frames)
    if "render" not in stages and "encode" not in stages:
        return
    shots = {
        "honey": ["macro", "lanes"],
        "sand": ["sand"],
        "boat": ["tank" if a.full_tank else "track"],
    }[scene]
    film = root / "films" / a.take
    take = film / "settings.json"
    signature = dict(
        shots=shots,
        width=a.width,
        samples=a.samples,
        source={s: digest(SOURCE / s) for s in ("render.py", "render_patterns.py", "harness.py")},
        configs={n: digest(root / n / "config.json") for n in names},
    )
    if take.exists():
        if json.loads(take.read_text()) != signature:
            p.error("Use another --take for changed render settings")
    elif "render" in stages:
        film.mkdir(parents=True, exist_ok=False)
        save(take, signature)
    else:
        p.error("Run the render stage first")
    if "render" in stages:
        if scene != "boat":
            module("render_patterns", root / "art")
        for shot in shots:
            render(root, film, shot, a)
    if "encode" in stages:
        encode(film, shots, scene, a.frames, a.width)


if __name__ == "__main__":
    main()

"""Render saved surfaces with Cycles. All timings use source frame numbers."""
import argparse
import hashlib
import fcntl
import importlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import sys
import time

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from anisompm.atelier import scene, look
from anisompm.presets import load
from anisompm import PRESETS


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=PRESETS)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--replay", default="replay")
    p.add_argument("--mesh", default="main")
    p.add_argument("--take", required=True)
    p.add_argument("--frames", nargs="+", type=int)
    p.add_argument("--first", type=int)
    p.add_argument("--last", type=int)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--threshold", type=float, default=0.012)
    p.add_argument("--engine", choices=["CPU", "OPTIX", "CUDA"], default="OPTIX")
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--view", default="AgX")
    p.add_argument("--look", default="AgX - Medium High Contrast")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--save-blend", action="store_true")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    a.root = a.root.resolve()
    a.height = a.height or round(a.width * 9 / 16)
    return a


def setup(a):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    scene.render.engine = "CYCLES"
    cc = scene.cycles
    scene.render.use_persistent_data = True
    cc.device = "CPU" if a.engine == "CPU" else "GPU"
    names = []
    if cc.device == "GPU":
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = a.engine
        pref.refresh_devices()
        for d in pref.devices:
            d.use = d.type == a.engine
            if d.use:
                names.append(d.name)
        if not names:
            raise RuntimeError("Requested GPU backend unavailable")
        print(a.engine, names, flush=True)
    cc.samples = a.samples
    cc.use_adaptive_sampling = a.threshold > 0
    cc.adaptive_threshold = max(0.0, a.threshold)
    cc.adaptive_min_samples = min(a.samples, max(a.samples // 4, 8))
    cc.use_denoising = not a.raw
    cc.denoiser = "OPENIMAGEDENOISE"
    cc.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(cc, "denoising_use_gpu"):
        cc.denoising_use_gpu = False
    cc.seed = 417
    cc.use_animated_seed = False
    cc.max_bounces = 9
    cc.diffuse_bounces = 2
    cc.glossy_bounces = 4
    cc.transmission_bounces = 7
    cc.transparent_max_bounces = 8
    cc.caustics_reflective = False
    cc.caustics_refractive = False
    cc.blur_glossy = 0.35
    cc.sample_clamp_indirect = 6.0
    cc.sample_clamp_direct = 12.0
    cc.pixel_filter_type = "BLACKMAN_HARRIS"
    cc.filter_width = 1.42
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = a.width
    scene.render.resolution_y = a.height
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 14
    scene.view_settings.view_transform = a.view
    scene.view_settings.look = a.look
    scene.view_settings.exposure = a.exposure
    return names


@contextmanager
def claim(destination, blocking=False):
    # On interruption the kernel releases the advisory lock. Another shard
    # may then fill in the frame without ever touching a partial PNG.
    with destination.with_suffix(".lock").open("a") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def render():
    a = options()
    driver = importlib.import_module("anisompm.set_" + a.case)
    meshdir = a.root / "mesh" / a.mesh / a.case
    meta = json.loads((a.root / a.replay / a.case / "config.json").read_text())
    shot = load(a.case, meta["config"])
    folder = a.root / "renders" / a.take / a.case
    folder.mkdir(exist_ok=True, parents=True)
    frames = a.frames or list(
        range(
            a.first if a.first is not None else meta["first"],
            1 + (a.last if a.last is not None else meta["last"]),
            a.stride,
        )
    )
    devices = setup(a)
    state = driver.prepare(shot, a)
    pars = {
        k: v
        for k, v in vars(a).items()
        if k not in ("root", "frames", "first", "last", "stride", "save_blend")
    }
    contributors = [
        Path(__file__),
        HERE / "atelier.py",
        HERE / ("set_" + a.case + ".py"),
        HERE / "presets.py",
        HERE / "presets.json",
    ]
    if a.case == "orange":
        contributors.extend(
            [
                HERE / "vesicles.py",
                HERE / "membranes.py",
                a.root / "assets" / "membranes.npz",
                a.root / "assets" / "vesicles_v2.npz",
            ]
        )
    pars.update(
        blender=bpy.app.version_string,
        sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in contributors},
        surface=json.loads((meshdir / "settings.json").read_text()),
        fps=shot.fps,
    )
    conf = folder / "look.json"
    with claim(conf, blocking=True):
        if not conf.exists():
            tmp = conf.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(pars, indent=2) + "\n")
            tmp.replace(conf)
        elif pars != json.loads(conf.read_text()):
            raise ValueError("Choose a new take for changed settings or sources")
    if scene.camera is None:
        look((0.0, 0.0, 0.0), 0.0, 0.0, 1.0)
    static = set(scene.objects)
    log = folder / f"render_{os.getpid()}.jsonl"
    for frame in frames:
        dest = folder / f"{frame:04d}.png"
        with claim(dest) as acquired:
            if not acquired or dest.exists():
                continue
            start = time.time()
            temp = dest.with_suffix(f".{os.getpid()}.part.png")
            for o in list(scene.objects):
                if o not in static:
                    bpy.data.objects.remove(o, do_unlink=True)
            for data in (bpy.data.meshes, bpy.data.curves):
                for item in list(data):
                    if item.users == 0:
                        data.remove(item)
            with np.load(meshdir / "frames" / f"{frame:04d}.npz") as mesh:
                driver.animate(shot, a, state, frame, mesh)
            cam = scene.camera
            bpy.context.view_layer.update()
            if a.save_blend:
                bpy.ops.wm.save_as_mainfile(
                    filepath=str(dest.with_suffix(".blend")), compress=True, copy=True
                )
            t = time.time()
            scene.render.filepath = str(temp)
            bpy.ops.render.render(write_still=True)
            if not temp.is_file() or temp.stat().st_size < 1000:
                raise RuntimeError(temp)
            temp.replace(dest)
            report = dict(
                case=a.case,
                frame=frame,
                devices=devices,
                build=t - start,
                seconds=time.time() - start,
                bytes=dest.stat().st_size,
                objects=len(scene.objects),
                camera=np.array(cam.matrix_world).tolist(),
                focus=cam.data.dof.focus_distance,
                lens=cam.data.lens,
                aperture=cam.data.dof.aperture_fstop,
            )
            with log.open("a") as f:
                f.write(json.dumps(report) + "\n")
            print("COMPLETE", a.take, a.case, frame, round(time.time() - start, 3), "s", flush=True)


if __name__ == "__main__":
    render()

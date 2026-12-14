"""Simulate a smoke preset, render saved centers, or encode a completed take."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from physstudio.paths import ROOT
from . import CRF, FPS, PRESETS, validate


def simulate(folder, scene, preset, frames):
    asset = None
    if scene == "suzanne":
        from .assets import suzanne

        asset = suzanne()
    from .flow import initialize

    initialize()
    study = preset["study"].copy()
    if frames is not None:
        study["frames"] = preset["first"] + frames
    if scene == "biplume":
        from .simulate import Study, record

        record(folder, Study(**study))
    else:
        from .plume import Plume, solve

        solve(folder, Plume(**study), asset)


def recording(folder, preset, frames):
    if not (folder / "complete.json").is_file():
        raise ValueError("The simulation is incomplete. Run simulate with a fresh output.")
    meta = json.loads((folder / "settings.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    end = done["last"]["index"]
    count = end + 1 - preset["first"]
    if (meta["study"] != dict(preset["study"], frames=end + 1)
            or not 2 <= count <= preset["study"]["frames"] - preset["first"]
            or done.get("reason", "requested") != "requested"):
        raise ValueError("The recording does not match the selected scene or is incomplete")
    if frames is not None and count != frames:
        raise ValueError("Use the saved frame count when replaying a recording")
    if "surface_sha256" in meta:
        if sha256((folder / "surface.npz").read_bytes()).hexdigest() != meta["surface_sha256"]:
            raise ValueError("The recorded Suzanne mesh has changed")
    return end


def render(folder, preset, end, args):
    first = preset["first"]
    count = end + 1 - first
    indices = args.indices or list(range(args.start, count, args.stride))
    if (not indices or len(indices) != len(set(indices))
            or min(indices) < 0 or max(indices) >= count):
        raise ValueError(f"Select distinct movie indices between 0 and {count - 1}")
    frames = [first + i for i in indices]
    view = preset["view"].copy()
    path = folder / "renders" / args.take / "take.json"
    previous = json.loads(path.read_text()) if path.is_file() else {}
    width = args.width or previous.get("width", view["width"])
    view.update(width=width, height=width * 9 // 8)
    # Keep the camera at its original speed when rendering just the opening.
    camera_end = preset["study"]["frames"] - 1
    if args.scene == "biplume":
        from .render import render as biplume

        biplume(argparse.Namespace(run=folder, take=args.take, start=first, end=end,
                                  indices=frames, camera_end=camera_end, **view))
    else:
        from .studio import Lens, render as studio

        studio(folder, args.take, Lens(**view), first, end, frames, camera_end)


def verify(folder, scene):
    report = folder / "verified.json"
    if scene == "biplume":
        from .verify import audit

        data = audit(folder)
        with report.open("x") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
    else:
        from .flow import initialize
        from .verify_plume import save

        initialize()
        save(folder, report)
    print(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, choices=PRESETS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--stage", choices=("all", "simulate", "render", "encode", "verify"),
                   default="all")
    p.add_argument("--frames", type=int, help="Number of movie frames, excluding warm-up")
    p.add_argument("--width", type=int, help="Render width in pixels, divisible by 16")
    p.add_argument("--take", default="main", help="Name for images and movie")
    p.add_argument("--indices", type=int, nargs="+", help="Zero-based movie indices to render")
    p.add_argument("--start", type=int, default=0, help="First movie index for a render worker")
    p.add_argument("--stride", type=int, default=1, help="Step between movie indices")
    a = p.parse_args()
    try:
        validate(a.scene, a.frames, a.width, a.gpu)
    except ValueError as exc:
        p.error(str(exc))
    if Path(a.take).name != a.take or a.take in ("", ".", ".."):
        p.error("Choose a single folder name for --take")
    if a.start < 0 or a.stride < 1 or (a.indices and (a.start or a.stride != 1)):
        p.error("Use --indices alone or a nonnegative --start and positive --stride")
    if a.stage != "render" and (a.indices or a.start or a.stride != 1):
        p.error("Frame selection requires --stage render")
    if a.width is not None and a.stage not in ("render", "all"):
        p.error("Set --width at render time")
    root = a.output.expanduser().resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    for var, name in (("WARP_CACHE_PATH", "warp"), ("TORCH_EXTENSIONS_DIR", "torch_extensions")):
        os.environ.setdefault(var, str(ROOT / ".cache" / name))
    preset = PRESETS[a.scene]
    folder = root / "replay" / a.scene
    if a.stage in ("all", "simulate"):
        if root.exists():
            p.error(f"Choose a fresh --output directory for simulation. Found {root}")
        simulate(folder, a.scene, preset, a.frames)
    end = recording(folder, preset, a.frames)
    if a.stage == "verify":
        verify(folder, a.scene)
    if a.stage in ("all", "render"):
        render(folder, preset, end, a)
    if a.stage in ("all", "encode"):
        from .encode import encode

        take = folder / "renders" / a.take
        meta = json.loads((take / "take.json").read_text())
        if (meta["start"], meta["end"]) != (preset["first"], end):
            p.error("The take interval differs from the recording")
        output = root / "videos" / a.take / (a.scene + ".mp4")
        encode([take], output, FPS, CRF)
        print(output)


if __name__ == "__main__":
    main()

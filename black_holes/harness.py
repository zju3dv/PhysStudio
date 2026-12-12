"""Generate black hole films, or replay a stage of a saved run."""
import argparse
import os
from pathlib import Path
from . import PRESETS, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", dest="case", choices=PRESETS, nargs="+", default=list(PRESETS))
    p.add_argument(
        "--stage", choices=["all", "simulate", "maps", "render", "encode"], default="all"
    )
    p.add_argument("--gpu", default="0")
    p.add_argument("--frames", type=int, help="Render this many frames from the start of each shot")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--take", default="main")
    p.add_argument("--ss", type=int, default=4, help="Samples along each pixel axis")
    p.add_argument("--shutter", type=float, default=0.38, help="Exposure in frames")
    p.add_argument(
        "--step", type=float, default=0.115, help="Ray step as a fraction of nearest lens distance"
    )
    p.add_argument("--indices", type=int, nargs="+", help="Render specific zero-based frames")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    try:
        validate(a.case, a.frames, a.width, a.gpu)
    except ValueError as e:
        p.error(str(e))
    if not __debug__ or len(set(a.case)) != len(a.case):
        p.error("Run without -O and select distinct scenes")
    if a.take in ("", ".", "..") or Path(a.take).name != a.take:
        p.error("Choose a single folder name for the take")
    if a.start < 0 or a.stride < 1 or (a.indices and (a.start or a.stride != 1)):
        p.error("Use --indices or a nonnegative --start and positive --stride")
    if (a.start or a.stride != 1 or a.indices) and a.stage != "render":
        p.error("Select --stage render to specify frame indices")
    if a.ss < 1 or not 0 <= a.shutter <= 1 or not 0.06 <= a.step <= 0.16:
        p.error("Use positive samples, shutter in [0, 1] and step in [0.06, 0.16]")
    root = a.output.expanduser().resolve()
    if a.stage == "all" and root.exists():
        p.error("Choose a new output or specify a stage for replay")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("WARP_CACHE_PATH", str(root / ".cache" / "warp"))
    states = root / "states"
    film = root / "films" / a.take
    if a.stage in ("all", "simulate"):
        from .simulate import save

        for k in a.case:
            save(k, states)
    if a.stage in ("all", "maps", "render"):
        from .materials import backgrounds

        sky = backgrounds()
        print("Backgrounds", sky, flush=True)
        if a.stage != "maps":
            from .render import render

            render(a, root, states, sky, film)
    if a.stage in ("all", "encode"):
        from .deliver import deliver

        deliver(film, root / "videos" / a.take, a.case)


if __name__ == "__main__":
    main()

"""Encode a complete take or a synchronized pair, then decode and audit the movie."""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def tool(*args):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    return subprocess.check_output(args, env=env, text=True)


def sequence(folder):
    meta = json.loads((folder / "take.json").read_text())
    frames = range(meta["start"], meta["end"] + 1)
    previous = None
    changes = []
    margin = min(meta["width"], meta["height"])
    bkg = round(255 * meta["background"])
    for i in frames:
        path = folder / f"{i:04}.png"
        report = json.loads(path.with_suffix(".json").read_text())
        if report["frame"] != i or report["opacity_sum"] <= 0:
            raise ValueError(f"Invalid report for {path}")
        with Image.open(path) as im:
            if im.size != (meta["width"], meta["height"]) or im.mode != "RGB":
                raise ValueError(f"Inconsistent frame {path}")
            reduced = np.asarray(im.resize((192, 192)), dtype=np.float32)
            rgb = np.asarray(im, dtype=np.int16)
        active = (np.abs(rgb - bkg) > 3).any(axis=2)
        ys = np.flatnonzero(active.any(axis=1))
        xs = np.flatnonzero(active.any(axis=0))
        if not len(xs):
            raise ValueError(f"Empty frame at {i}")
        margin = min(
            margin,
            int(xs.min()),
            int(ys.min()),
            int(meta["width"] - 1 - xs.max()),
            int(meta["height"] - 1 - ys.max()),
        )
        if previous is not None:
            changes.append(float(np.abs(reduced - previous).mean()))
        previous = reduced
    if margin == 0:
        raise ValueError(f"Foreground reaches the boundary in {folder}")
    audit = {"take": folder.name, "margin_px_at_4_codes": margin}
    if changes:
        audit.update(
            preview_delta_min=min(changes),
            preview_delta_median=float(np.median(changes)),
            preview_delta_max=max(changes),
            peak_at_frame=int(np.argmax(changes) + 1 + frames.start),
        )
    return meta, audit


def encode(takes, output, fps=24, crf=15):
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new output with .mp4 extension")
    if not 1 <= len(takes) <= 3:
        raise ValueError("Choose one to three panels")
    output.parent.mkdir(exist_ok=True, parents=True)
    pairs = [sequence(t) for t in takes]
    ref = pairs[0][0]
    if any(any(m[k] != ref[k] for k in ("start", "end", "height")) for m, _ in pairs):
        raise ValueError("Take intervals and heights must match")
    n = ref["end"] - ref["start"] + 1
    width = sum(m["width"] for m, _ in pairs)
    target = output.with_suffix(".part.mp4")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-filter_threads",
        "2",
        "-filter_complex_threads",
        "2",
    ]
    for path in takes:
        args += [
            "-framerate",
            str(fps),
            "-start_number",
            str(ref["start"]),
            "-threads",
            "2",
            "-i",
            str(path / "%04d.png"),
        ]
    filt = "".join(f"[{i}:v]" for i in range(len(takes)))
    if len(takes) > 1:
        filt += f"hstack=inputs={len(takes)},"
    filt += "scale=iw:ih:in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p[out]"
    args += [
        "-filter_complex",
        filt,
        "-map",
        "[out]",
        "-frames:v",
        str(n),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-threads",
        "6",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(target),
    ]
    tool(*args)
    probe = json.loads(
        tool(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
            str(target),
        )
    )["streams"][0]
    sums = tool(
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "3",
        "-i",
        str(target),
        "-vsync",
        "0",
        "-f",
        "framemd5",
        "-",
    )
    lines = [r.split(",") for r in sums.splitlines() if not r.startswith("#") and r]
    pts = [int(r[2]) for r in lines]
    distinct = len({r[-1] for r in lines})
    if not (
        len(lines) == n == distinct
        and pts == list(range(n))
        and probe["width"] == width
        and probe["height"] == ref["height"]
        and probe["pix_fmt"] == "yuv420p"
        and Fraction(probe["avg_frame_rate"]) == fps
        and abs(float(probe["duration"]) - n / fps) < 1.0e-4
    ):
        raise ValueError(f"MP4 audit failed, {n=}, {distinct=}, {probe=}")
    data = target.read_bytes()
    result = {
        "file": output.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "frames": len(pts),
        "distinct": distinct,
        "fps": fps,
        "seconds": n / fps,
        "width": width,
        "height": ref["height"],
        "codec": probe["codec_name"],
        "pixel_format": probe["pix_fmt"],
        "color_space": probe["color_space"],
        "crf": crf,
        "first": ref["start"],
        "last": ref["end"],
        "panels": [item for _, item in pairs],
    }
    target.replace(output)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("takes", type=Path, nargs="+")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--crf", type=int, default=15)
    a = p.parse_args()
    encode(a.takes, a.output, a.fps, a.crf)

"""Encode a complete take, check its timing and generate an offline player."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from . import PRESETS

FPS = 24


def ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-threads", "3", *map(str, args)],
        check=True,
    )


def probe(file, n, width):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            file,
        ]
    )
    m = json.loads(data)["streams"][0]
    if (
        int(m["nb_frames"]) != n
        or abs(float(m["duration"]) - n / FPS) > 0.001
        or m["avg_frame_rate"] != f"{FPS}/1"
        or m["pix_fmt"] != "yuv420p"
        or m["width"] != width
        or m["height"] != width * 9 // 16
    ):
        raise ValueError(f"Unexpected movie properties in {file}")
    ffmpeg("-i", file, "-f", "null", "-")
    return dict(m, bytes=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def deliver(film, out, cases):
    if out.exists():
        raise FileExistsError(f"Choose a fresh take. Video directory exists at {out}")
    meta = {k: json.loads((film / k / "render.json").read_text()) for k in cases}
    widths = {v["width"] for v in meta.values()}
    if len(widths) != 1:
        raise ValueError("All shots in a reel must have the same width")
    width = widths.pop()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "videos"
        stage.mkdir()
        report = {}
        for k in cases:
            count = meta[k]["frames"]
            folder = film / k
            if sorted(f.name for f in folder.glob("*.jpg")) != [
                f"{i:04d}.jpg" for i in range(count)
            ]:
                raise ValueError(f"Incomplete frame set in {folder}")
            path = stage / f"{k}.mp4"
            ffmpeg(
                "-framerate",
                FPS,
                "-start_number",
                0,
                "-i",
                folder / "%04d.jpg",
                "-vf",
                "scale=in_color_matrix=bt601:out_color_matrix=bt709:in_range=pc:out_range=tv,format=yuv420p",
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
                15,
                "-threads",
                6,
                "-movflags",
                "+faststart",
                path,
            )
            report[k] = probe(path, count, width)
            i = min(count - 1, dict(corona=209, caustic=96, binary=279)[k])
            ffmpeg(
                "-i",
                path,
                "-vf",
                f"select=eq(n\\,{i})",
                "-frames:v",
                1,
                "-q:v",
                2,
                stage / f"{k}.jpg",
            )
        names = {k: PRESETS[k]["title"] for k in cases}
        if len(cases) > 1:
            sequence = stage / "sequence.txt"
            # The container duration can be rounded up to milliseconds.
            sequence.write_text(
                "".join(
                    f"file '{k}.mp4'\nduration {meta[k]['frames'] / FPS:.9f}\n"
                    for k in cases
                )
            )
            reel = stage / "black_holes.mp4"
            ffmpeg(
                "-f",
                "concat",
                "-safe",
                0,
                "-i",
                sequence,
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                reel,
            )
            report["black_holes"] = probe(reel, sum(v["frames"] for v in meta.values()), width)
            names = {"black_holes": "Black Holes", **names}
        html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PhysStudio · Black Holes</title>
<style>body{width:min(92vw,1200px);margin:5vh auto;background:#080b12;color:#f6ece2;font:16px system-ui}
video{width:100%;aspect-ratio:16/9;border-radius:8px}h2{font-weight:500;margin:1.8em 0 .6em}</style>"""
        for k, title in names.items():
            poster = cases[0] if k == "black_holes" else k
            html += f'<h2>{title}</h2><video controls playsinline loop preload="none" src="{k}.mp4" poster="{poster}.jpg"></video>'
        (stage / "index.html").write_text(html + "</html>")
        (stage / "verification.json").write_text(json.dumps(report, indent=2))
        stage.rename(out)
        print(out / "index.html", flush=True)

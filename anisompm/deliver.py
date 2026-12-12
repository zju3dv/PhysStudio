"""Encode contiguous frames and verify every decoded timestamp in the output."""
import json
import os
import subprocess

from PIL import Image

from . import FPS, PRESETS
from .fetch import digest


def call(*args):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    return subprocess.check_output([str(x) for x in args], env=env)


def verify(path, n, width, height):
    info = json.loads(call("ffprobe", "-v", "error", "-show_streams", "-of", "json", path))
    (track,) = info["streams"]
    if not (
        track["codec_name"] == "h264"
        and track["pix_fmt"] == "yuv420p"
        and track["color_space"] == "bt709"
        and (track["width"], track["height"]) == (width, height)
        and track["avg_frame_rate"] == f"{FPS}/1"
        and int(track["nb_frames"]) == n
        and abs(float(track["duration"]) - n / FPS) < 0.00002
    ):
        raise ValueError(f"Unexpected video stream in {path}")
    out = call(
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-threads",
        4,
        "-i",
        path,
        "-vsync",
        0,
        "-threads",
        3,
        "-f",
        "framemd5",
        "-",
    )
    lines = [s.split(",") for s in out.decode().splitlines() if not s.startswith("#")]
    if len(lines) != n or any(int(row[2]) != i for i, row in enumerate(lines)):
        raise ValueError(f"Missing, unreadable or non-uniform frames in {path}")
    hashes = [row[-1].strip() for row in lines]
    repeats = [i + 1 for i, (a, b) in enumerate(zip(hashes, hashes[1:])) if a == b]
    return dict(
        frames=n,
        width=width,
        height=height,
        fps=FPS,
        duration=n / FPS,
        codec=track["codec_name"],
        bytes=path.stat().st_size,
        sha256=digest(path),
        adjacent_repeats=repeats,
        decoded_md5=hashes,
    )


def encode(root, case, take, meta):
    source = root / "renders" / take / case
    look = json.loads((source / "look.json").read_text())
    dest = root / "videos" / take
    dest.mkdir(exist_ok=True, parents=True)
    first = meta["film_first"]
    count = meta["film_frames"]
    w, h = look["width"], look["height"]
    if look["case"] != case or look["surface"]["config"] != digest(
        root / "replay" / case / "config.json"
    ):
        raise ValueError("This take does not match the recorded simulation")
    hashes = {}
    for i in range(first, first + count):
        path = source / f"{i:04d}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Render the missing frame {path} before encoding")
        with Image.open(path) as image:
            if image.size != (w, h) or image.mode != "RGB":
                raise ValueError(f"Unexpected PNG format in {path}")
            image.verify()
        hashes[path.name] = digest(path)
    movie = dest / (case + ".mp4")
    report = movie.with_suffix(".json")
    settings = dict(case=case, first=first, look=look, hashes=hashes)
    if movie.exists():
        prior = json.loads(report.read_text())
        if prior["configuration"] != settings or prior["video"] != verify(movie, count, w, h):
            raise ValueError(f"Existing film or its inputs changed. Use another take for {case}.")
        return
    tmp = movie.with_suffix(f".{os.getpid()}.part.mp4")
    call(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-y",
        "-filter_threads",
        3,
        "-threads",
        3,
        "-framerate",
        FPS,
        "-start_number",
        first,
        "-i",
        source / "%04d.png",
        "-an",
        "-frames:v",
        count,
        "-vf",
        f"scale={w}:{h}:flags=lanczos+accurate_rnd:in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        6,
        "-preset",
        "slow",
        "-crf",
        15,
        "-g",
        48,
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        tmp,
    )
    data = dict(configuration=settings, video=verify(tmp, count, w, h))
    report.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(movie)
    print(movie, count, "frames", data["video"]["bytes"], "bytes", flush=True)


def overview(root, cases, take):
    """Offer local playback. Preserve the explicit case order of a multi-scene run."""
    folder = root / "videos" / take
    rows = []
    for case in cases:
        title = PRESETS[case]["title"]
        rows.append(
            f'<article><video controls loop muted playsinline preload="metadata" src="{case}.mp4"></video>'
            f'<h2><a href="{case}.mp4">{title}</a></h2></article>'
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhysStudio · AnisoMPM</title><style>
body{margin:5vw auto;width:90vw;background:#101319;color:#fff;font:16px system-ui}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:2vw}
video{width:100%;aspect-ratio:16/9;background:#161b22}a{color:#ffca96;text-decoration:none}
h1{font-size:clamp(28px,4vw,62px);letter-spacing:-.04em}h2{font-size:1.1rem}
</style><h1>PhysStudio · AnisoMPM</h1><main>"""
    (folder / "index.html").write_text(html + "\n".join(rows) + "</main></html>\n")

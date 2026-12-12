"""Apply a fixed shot curve to RGB frames, encode H.264 and verify the stream."""
from pathlib import Path
import json

import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from ..records import digest, write


def encode(root, cfg, src, target):
    meta = json.loads((src / "settings.json").read_text())
    count = cfg["frames"]
    w, h = meta["width"], meta["height"]
    if meta["scene"] != cfg["name"] or meta["surfaces"] != digest(root / "surfaces.json"):
        raise ValueError("Render settings and recording do not match")
    hashes = []
    for i in range(count):
        path = src / f"{i:04d}.png"
        with Image.open(path) as im:
            if im.mode != "RGB" or im.size != (w, h):
                raise ValueError(f"Unexpected frame format {path}")
        record = json.loads(path.with_suffix(".json").read_text())
        if record["frame"] != i or record["sha256"] != digest(path):
            raise ValueError(f"Frame changed after rendering: {path}")
        hashes.append(record["sha256"])
    if len(set(hashes)) != count:
        raise ValueError("Repeated frame in input sequence")
    shot = meta["shot"]
    curve = f"format=gbrp16le,curves=all='{shot['curve']}',format=rgb24"
    conversion = "scale=iw:ih:flags=lanczos+accurate_rnd:in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-filter_threads",
        "2",
        "-threads",
        "3",
        "-framerate",
        "24",
        "-i",
        str(src / "%04d.png"),
    ]
    with TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder) / target.name
        subprocess.run(
            [
                *cmd,
                "-vf",
                curve + "," + conversion,
                "-frames:v",
                str(count),
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "5",
                "-preset",
                "medium",
                "-crf",
                "16",
                "-g",
                "48",
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-movflags",
                "+faststart",
                tmp,
            ],
            check=True,
        )
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_entries",
                    "stream=codec_name,pix_fmt,nb_read_frames,width,height,avg_frame_rate,duration,color_space",
                    "-of",
                    "json",
                    tmp,
                ]
            )
        )
        (stream,) = info["streams"]
        expected = dict(
            codec_name="h264",
            width=w,
            height=h,
            avg_frame_rate="24/1",
            color_space="bt709",
            nb_read_frames=str(count),
            pix_fmt="yuv420p",
        )
        if (
            any(stream.get(k) != v for k, v in expected.items())
            or abs(float(stream["duration"]) - count / 24) > 0.001
        ):
            raise ValueError(stream)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "4",
                "-i",
                tmp,
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        poster = Path(folder) / "poster.jpg"
        index = shot["poster"] if count > shot["poster"] else count - 1
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-filter_threads",
                "1",
                "-threads",
                "1",
                "-i",
                src / f"{index:04d}.png",
                "-vf",
                curve,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                poster,
            ],
            check=True,
        )
        poster.replace(target.with_suffix(".jpg"))
        tmp.replace(target)
    write(
        target.with_suffix(".json"),
        dict(
            stream=stream,
            sha256=digest(target),
            frames=hashes,
            poster_frame=index,
            size_bytes=target.stat().st_size,
            curve=curve,
        ),
    )
    print(target, flush=True)

"""Encode linear-time films, verify their streams and build an offline gallery."""
import hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

TITLES = dict(lily="Stargazer Lily", rose="Coral Rose", dahlia="Sunset Dahlia")


def ff(*args):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    return subprocess.run(list(map(str, args)), env=env, check=True, stdout=subprocess.PIPE).stdout


def verify(p, count, width):
    info = json.loads(ff("ffprobe", "-v", "error", "-show_streams", "-of", "json", p))["streams"][0]
    assert (info["width"], info["height"]) == (width, width * 9 // 16)
    assert info["r_frame_rate"] == info["avg_frame_rate"] == "24/1"
    assert int(info["nb_frames"]) == count and abs(float(info["duration"]) - count / 24) < 1e-5
    assert info["pix_fmt"] == "yuv420p" and info["codec_name"] == "h264"
    raw = ff(
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-threads",
        3,
        "-i",
        p,
        "-vf",
        "scale=192:108:flags=area",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(count, 108, 192, 3)
    delta = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean((1, 2, 3))
    assert frames.std((1, 2, 3)).min() > 5
    return dict(
        frames=count,
        width=width,
        height=info["height"],
        fps=24,
        duration=float(info["duration"]),
        file=p.name,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        bytes=p.stat().st_size,
        identical_pairs=np.flatnonzero(delta == 0).tolist(),
        motion=delta.tolist(),
    )


def encode(film, dest, k):
    meta = json.loads((film / "render.json").read_text())
    n = meta["frames"]
    dest.mkdir(parents=True, exist_ok=True)
    assert sorted(film.glob("????.png")) == [film / f"{i:04d}.png" for i in range(n)]
    tmp = dest / (k + ".tmp.mp4")
    ff(
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-y",
        "-threads",
        3,
        "-framerate",
        24,
        "-i",
        film / "%04d.png",
        "-filter_threads",
        3,
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        17,
        "-preset",
        "medium",
        "-threads",
        6,
        "-an",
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
    out = dest / (k + ".mp4")
    tmp.replace(out)
    report = verify(out, n, meta["width"])
    (dest / (k + ".json")).write_text(json.dumps(report, indent=2))
    Image.open(film / f"{n-1:04d}.png").convert("RGB").save(dest / (k + ".jpg"), quality=96)
    print(out, report["frames"], report["duration"], report["bytes"], flush=True)
    return report


def gallery(dest, cases):
    reports = [json.loads((dest / (k + ".json")).read_text()) for k in cases]
    if len(cases) > 1:
        assert all(r["width"] == reports[0]["width"] for r in reports)
        paths = dest / "playlist.txt"
        # The MP4 movie header can round to milliseconds. Keep the sample clock
        # continuous even for a shot with a fractional number of milliseconds.
        paths.write_text(
            "".join(f"file '{r['file']}'\nduration {r['frames']/24:.9f}\n" for r in reports)
        )
        reel = dest / "anthesis.mp4"
        ff(
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            1,
            "-i",
            paths,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            reel,
        )
        report = verify(reel, sum(r["frames"] for r in reports), reports[0]["width"])
        (dest / "anthesis.json").write_text(json.dumps(report, indent=2))
        print("Reel", reel, report["duration"], flush=True)
    else:
        reel = dest / reports[0]["file"]
    cards = "".join(
        f'<button data-src="{k}.mp4"><img src="{k}.jpg" alt="">{TITLES[k]}</button>' for k in cases
    )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Anthesis · PhysStudio</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box} body{margin:0 auto;max-width:1140px;padding:2.6vh 4vw 4vh;color:#eee9dc;background:#101b1a;font:16px system-ui,sans-serif}
header,nav{display:flex;align-items:center;justify-content:space-between;gap:1.4vw}
h1{font:normal clamp(29px,4vw,51px) Georgia,serif;margin:0 0 .4em}span{letter-spacing:.24em;font-size:11px}
video{width:100%;max-height:65vh;aspect-ratio:16/9;display:block;background:#0b1414}
button{background:none;color:inherit;font:inherit;border:0;padding:0;text-align:left;cursor:pointer}
img{width:100%;display:block;margin:1em 0 .6em}nav button{flex:1}button:hover,button:focus{color:#ffb58d}
@media(max-width:600px){body{font-size:13px}}
</style><header><h1>Anthesis</h1><span>PHYSSTUDIO</span><button data-src="REEL">Play all ↗</button></header>
<video src="REEL" controls autoplay muted loop playsinline></video><nav>CARDS</nav>
<script>const v=document.querySelector('video');for(const b of document.querySelectorAll('button'))b.onclick=()=>{v.src=b.dataset.src;v.play()}</script></html>"""
    (dest / "index.html").write_text(page.replace("REEL", reel.name).replace("CARDS", cards))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("film", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--case", choices=TITLES, nargs="+", default=list(TITLES))
    p.add_argument("--gallery-only", action="store_true")
    args = p.parse_args()
    if not args.gallery_only:
        for k in args.case:
            encode(args.film / k, args.dest, k)
    gallery(args.dest, args.case)

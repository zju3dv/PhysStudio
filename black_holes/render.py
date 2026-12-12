"""Replay saved trajectories and disk initial data with a curved-ray camera."""
import shutil
import ctypes as ct
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import warp as wp
from . import HERE
from .simulate import advection, NR, NA
from .materials import digest


def library(root):
    if not __debug__:
        raise RuntimeError("Run without -O for device layout checks")
    if not torch.cuda.is_available():
        raise RuntimeError("This ray tracer requires a visible CUDA GPU")
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_device(0)
    toolkit = os.environ.get("CUDA_HOME")
    nvcc = Path(toolkit) / "bin" / "nvcc" if toolkit else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file():
        raise FileNotFoundError("Install the CUDA toolkit and put nvcc on PATH or set CUDA_HOME")
    cap = "".join(map(str, torch.cuda.get_device_capability()))
    cu = HERE / "geodesic.cu"
    stamp = hashlib.sha256(cu.read_bytes()).hexdigest()[:12]
    dst = root / "build" / f"optics-{stamp}-sm{cap}.so"
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.exists():
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                str(nvcc),
                "-O3",
                "--use_fast_math",
                "-arch=sm_" + cap,
                "-std=c++17",
                "-shared",
                "-Xcompiler=-fPIC",
                str(cu),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.rename(dst)
    lib = ct.CDLL(str(dst.absolute()))
    P, I = ct.c_void_p, ct.c_int
    lib.check.argtypes = [P, P, I, ct.c_float, ct.c_float]
    lib.film.argtypes = [P, I, I, I, P, P, P, P, P, I]
    return lib


def camera(c, state, index, step, offset):
    t = np.clip(index + offset, 0, c["frames"] - 1)
    i = min(int(t), c["frames"] - 2)

    def interp(name):
        a = state[name]
        return a[i] + (a[i + 1] - a[i]) * (t - i)

    az, el, roll, field = interp("camera")
    dist = c["observer"]
    f = np.array([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), -np.sin(el)])
    r = np.array([np.cos(az), np.sin(az), 0])
    u = np.cross(r, f)
    pos = interp("centers")
    co, si = np.cos(roll), np.sin(roll)
    return np.float32(
        np.r_[
            pos.ravel(),
            interp("velocities").ravel(),
            c["masses"],
            c["outer"],
            pos.mean(0) - dist * f,
            f,
            r * co + u * si,
            u * co - r * si,
            field,
            step,
            dist,
            ["corona", "caustic", "binary"].index(c["case"]),
            interp("time") - state["time"][index],
        ]
    )


def develop(raw, case):
    # Film halation, broad veiling glare and a gentle highlight shoulder.
    base = raw.permute(2, 0, 1)[None]
    out = base
    blur = base
    size = base.shape[2:]
    for coeff in [0.047, 0.043, 0.041, 0.034, 0.022, 0.013, 0.006, 0.002]:
        blur = F.avg_pool2d(blur, 2, ceil_mode=True)
        h = F.avg_pool2d(blur, 3, 1, 1, count_include_pad=False)
        out = out + coeff * F.interpolate(h, size=size, mode="bilinear", align_corners=False)
    z = out[0].permute(1, 2, 0)
    ny, nx = z.shape[:2]
    y = torch.linspace(-1, 1, ny, device="cuda")[:, None]
    x = torch.linspace(-1, 1, nx, device="cuda")[None, :]
    vignette = (1 - 0.17 * x * x - 0.13 * y * y).clamp_min(0.52)
    z = z * vignette[..., None] * (0.88 if case != "caustic" else 0.66)
    z = (1.085 * z / (0.85 + z)).clamp(0, 1).pow(0.563)
    return (z * 255 + 0.5).clamp(0, 255).byte().contiguous().cpu().numpy()


def render(args, root, states, sky, output):
    if (
        args.ss < 1
        or args.width < 32
        or not 0 <= args.shutter <= 1
        or not 0.06 <= args.step <= 0.16
    ):
        raise ValueError("Invalid resolution, sample count, shutter or step")
    # One stratum of exposure time per spatial subsample.
    nsub = args.ss**2
    offsets = args.shutter * ((np.random.default_rng(733).permutation(nsub) + 0.5) / nsub - 0.5)
    lib = library(root)
    dim = (args.width * 9 // 16, args.width)
    rgb = torch.empty((*dim, 3), device="cuda")
    stars, source = [
        torch.from_numpy(np.ascontiguousarray(np.load(sky / (k + ".npy")))).cuda()
        for k in ("stars", "galaxy")
    ]
    assert stars.shape == (2048, 4096, 3) and source.shape == (1536, 1536, 3)
    assert stars.dtype == source.dtype == rgb.dtype == torch.float32
    for case in args.case:
        inp = states / case
        cfg = json.loads((inp / "config.json").read_text())
        with np.load(inp / "trajectory.npz") as record:
            state = dict(record)
        dst = output / case
        dst.mkdir(exist_ok=True, parents=True)
        n = cfg["frames"]
        count = args.frames or n
        if cfg["case"] != case or count > n:
            raise ValueError("Scene and recording disagree")
        inputs = {
            p.name: digest(p)
            for p in [
                inp / "trajectory.npz",
                inp / "config.json",
                *sorted(inp.glob("emission_*.npy")),
                sky / "hashes.json",
            ]
        }
        meta = dict(
            width=args.width,
            ss=args.ss,
            shutter=args.shutter,
            step=args.step,
            frames=count,
            inputs=inputs,
            source={
                p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()
                for p in ["geodesic.cu", "render.py", "simulate.py", "sky.py", "materials.py"]
            },
        )
        path = dst / "render.json"
        if path.exists() and json.loads(path.read_text()) != meta:
            raise ValueError("Choose a fresh output folder")
        if not path.exists():
            temp = path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(meta, indent=2))
            temp.rename(path)
        fields = []
        for j in range({"corona": 1, "caustic": 0, "binary": 2}[case]):
            m = np.load(inp / f"emission_{j}.npy")
            assert m.shape == (NR, NA) and m.dtype == np.float32
            src = wp.array(m, dtype=wp.float32, device="cuda:0")
            fields.append((src, wp.empty_like(src)))
        frames = args.indices or range(args.start, count, args.stride)
        if args.indices and any(not 0 <= i < count for i in frames):
            raise ValueError(f"Frame index outside [0, {count})")
        if args.start >= count:
            raise ValueError("Start is outside the requested recording")
        for i in frames:
            dest = dst / f"{i:04d}.jpg"
            if dest.exists():
                with Image.open(dest) as im:
                    if im.size != dim[::-1]:
                        raise ValueError(f"Wrong frame size in {dest}")
                    im.load()
                continue
            start = time.perf_counter()
            buf = [0, 0]
            for j, (src, adv) in enumerate(fields):
                t = state["time"][i] / cfg["masses"][j]
                wp.launch(advection, src.shape, inputs=[src, adv, float(t), 1.0], device="cuda:0")
                buf[j] = adv.ptr
            w = torch.from_numpy(
                np.stack([camera(cfg, state, i, args.step, t) for t in offsets])
            ).cuda()
            assert w.shape == (nsub, 33) and w.is_contiguous()
            wp.synchronize_device("cuda:0")
            torch.cuda.synchronize()
            status = lib.film(
                rgb.data_ptr(),
                dim[1],
                dim[0],
                args.ss,
                w.data_ptr(),
                stars.data_ptr(),
                source.data_ptr(),
                *buf,
                int(case == "binary"),
            )
            if status:
                raise RuntimeError(f"CUDA error {status}")
            image = develop(rgb, case)
            if not np.any(image):
                raise ValueError("Black frame")
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            Image.fromarray(image).save(tmp, format="JPEG", quality=97, subsampling=0)
            tmp.rename(dest)
            if args.indices or i % 8 < args.stride or i == count - 1:
                print(
                    case,
                    i,
                    round(time.perf_counter() - start, 3),
                    round(image.mean(), 2),
                    flush=True,
                )

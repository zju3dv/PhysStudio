"""Recover the recorded crack surfaces with a run-local C++ extension."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
import time
from types import SimpleNamespace

import numpy as np

from . import HERE, PRESETS
from .fetch import digest
from .presets import frame_matrix


def extension(directory):
    import pybind11

    directory.mkdir(parents=True, exist_ok=True)
    compiler = shlex.split(os.getenv("CXX", "g++"))
    eigen = Path(os.getenv("EIGEN3_INCLUDE_DIR", "/usr/include/eigen3")).expanduser()
    if not (eigen / "Eigen/Core").is_file():
        raise FileNotFoundError(
            "Install Eigen 3 or set EIGEN3_INCLUDE_DIR to its include directory"
        )
    src = HERE / "topology.cpp"
    key = f"{digest(src)[:16]}-{pybind11.__version__}"
    lib = directory / ("_aniso_surface-" + key + sysconfig.get_config_var("EXT_SUFFIX"))
    if not lib.exists():
        temp = lib.with_suffix(f".{os.getpid()}.tmp")
        args = [
            *compiler,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-fopenmp",
            "-fPIC",
            "-shared",
            "-I" + str(eigen),
            "-I" + pybind11.get_include(),
            "-I" + sysconfig.get_path("include"),
            str(src),
            "-o",
            str(temp),
        ]
        subprocess.run(args, check=True, env=dict(os.environ, TMPDIR=str(directory.resolve())))
        temp.replace(lib)
        (directory / "compile.json").write_text(json.dumps(args, indent=2) + "\n")
    spec = importlib.util.spec_from_file_location("_aniso_surface", lib)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, **arrays):
    temp = path.with_suffix(f".{os.getpid()}.part")
    with temp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(temp, path)


def audit(mesh):
    t = mesh["tri"]
    x = mesh["x"]
    a = t.ravel().astype("int64")
    b = t[:, [1, 2, 0]].ravel().astype("int64")
    edges = np.minimum(a, b) * len(x) + np.maximum(a, b)
    ids, q = np.unique(edges, return_inverse=True)
    q = q.ravel()
    n = np.bincount(q)
    signed = np.bincount(q, weights=np.sign(a - b))
    lengths = np.linalg.norm(x[ids // len(x)] - x[ids % len(x)], axis=1)
    u, v, w = x[t].transpose(1, 0, 2)
    volume = np.sum((np.cross(v - u, w - u) * u).sum(1), dtype="d") / 6.0
    return dict(
        open=int(np.sum(n == 1)),
        multi=int(np.sum(n > 2)),
        unbalanced=int(np.sum(signed != 0)),
        length_max=float(lengths.max()),
        length_p99=float(np.percentile(lengths, 99)),
        volume=volume,
    )


def extract(name, opts):
    root = opts.root
    src = root / opts.replay / name
    out = root / "mesh" / opts.version / name
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "config.json").read_text())
    assert meta["config"]["name"] == name
    asset = root / "assets" / meta["asset"]
    assert digest(asset) == meta["asset_sha256"]
    start, end = meta["first"], meta["last"]
    path = lambda i: src / "frames" / f"{i:04d}.npz"
    ns = extension(root / "build")
    with np.load(asset) as z:
        x0 = z["x"]
        ids = z["ids"] if "ids" in z else np.zeros(len(x0), np.int32)
        cells = z["tet"]
        if name == "orange" and opts.skin:
            with np.load(root / "assets" / opts.skin) as s:
                assert str(s["asset_sha256"]) == meta["asset_sha256"]
                cells = s["tet"]
        obj = ns.Surface(x0, cells, ids)
    ref = frame_matrix(name, x0, meta["config"]["mode"])
    cache = out / "history.npz"
    settings = dict(
        replay=opts.replay,
        config=digest(src / "config.json"),
        sources={
            p.name: digest(p)
            for p in (Path(__file__), HERE / "topology.cpp", HERE / "membranes.py")
        },
        limit=opts.limit,
        ceiling=opts.ceiling,
        gate=opts.gate,
        steps=opts.steps,
        mix=opts.mix,
        rough=opts.rough,
    )
    if name == "orange" and opts.skin:
        settings["skin"] = digest(root / "assets" / opts.skin)
    if opts.rest_steps:
        settings.update(rest_steps=opts.rest_steps, rest_amount=opts.rest_amount)
    if not cache.is_file() or not (out / "settings.json").is_file():
        t = time.time()
        obj.build()
        counts = []
        for k in range(start, end + 1):
            with np.load(path(k)) as s:
                count = obj.accumulate(s["x"], s["d"], k, opts.limit, opts.ceiling, opts.gate)
            counts.append(count)
            if k == start or k == end or k % 20 == 0:
                print(name, k, count, "%.2fs" % (time.time() - t), flush=True)
        history = obj.history()
        save(cache, **history, counts=counts, first=start, last=end)
        (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    else:
        if settings != json.loads((out / "settings.json").read_text()):
            raise ValueError("Use a new version for changed settings")
    with np.load(cache) as h:
        obj.set_history(h["failure"], h["exterior"])
    obj.setup()
    if opts.rest_steps:
        obj.smooth_reference(opts.rest_steps, opts.rest_amount)
    frames = range(meta["film_first"], meta["film_first"] + meta["film_frames"])
    (out / "frames").mkdir(exist_ok=True)
    for k in frames:
        assert start <= k <= end
        dest = out / "frames" / f"{k:04d}.npz"
        if dest.exists():
            continue
        t = time.time()
        with np.load(path(k)) as s:
            m = obj.frame(
                s["x"], s["F"].astype("f"), ref, s["d"], k, opts.steps, opts.mix, opts.rough
            )
        assert np.all(np.isfinite(m["x"])) and np.all(np.isfinite(m["X"]))
        stats = audit(m) if k in (frames[0], frames[-1]) else {}
        print(
            name,
            k,
            len(m["x"]),
            len(m["tri"]),
            m["inner"],
            stats,
            "%.2fs" % (time.time() - t),
            flush=True,
        )
        if stats and (stats["open"] or stats["unbalanced"]):
            raise ValueError(f"Open boundary at {k} in {name}: {stats}")
        save(dest, **m)


def reconstruct(case, root, meta):
    settings = dict(
        limit=2.15,
        ceiling=3.4,
        gate=0.1,
        steps=6,
        mix=0.41,
        rough=0.54,
        rest_steps=0,
        rest_amount=0.68,
        skin=None,
    )
    settings.update(PRESETS[case]["surface"])
    opts = SimpleNamespace(root=root, replay="replay", version="main", **settings)
    extract(case, opts)
    if case == "orange":
        from .membranes import bind

        strands = root / "assets" / "membranes.npz"
        if not strands.exists():
            dest = strands.with_suffix(f".{os.getpid()}.npz")
            bind(root, opts.replay, opts.version, dest)
            dest.replace(strands)

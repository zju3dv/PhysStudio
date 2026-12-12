"""Prepare rest sites, volume quadrature and render-only citrus connectivity."""
import os
import numpy as np
from .fetch import require, digest, ASSETS

OFFSETS = dict(pork=(2.0, 2.0, 2.0), meat=(2.0, 1.0, 2.0), orange=(2.0, 2.0, 2.0))


def load_medit(path, case):
    with open(path, "rb") as f:
        while (line := f.readline()) and line.strip() != b"Vertices":
            pass
        nv = int(f.readline())
        x = (
            np.fromstring(f.read().split(b"Triangles")[0], dtype=np.float64, sep=" ")
            .reshape(nv, 4)[:, :3]
            .copy()
        )
        x -= OFFSETS[case]
        f.seek(0)
        tdata = f.read().split(b"Tetrahedra")[1].split(b"End")[0]
        t = np.fromstring(tdata, dtype=np.int32, sep=" ")
        t = t[1:].reshape(t[0], 5)[:, :4].copy() - 1
        assert t.min() == 0 and t.max() == nv - 1
    vol = 0.0
    for k in range(0, len(t), 200000):
        q = x[t[k : k + 200000]]
        det = np.einsum(
            "ij,ij->i", q[:, 1] - q[:, 0], np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0])
        )
        assert det.min() > -1e-9 or det.max() < 1e-9, (det.min(), det.max())
        vol += np.abs(det).sum() / 6
    print(
        case,
        len(x),
        len(t),
        x.min(0),
        x.mean(0),
        x.max(0),
        vol,
        "dx",
        (vol * 7 / nv) ** (1 / 3),
        flush=True,
    )
    return dict(x=x.astype("f"), tet=t, volume=vol, source=digest(path))


def prepare(root, name):
    assets = root / "assets"
    assets.mkdir(exist_ok=True, parents=True)
    path = assets / (name + ".npz")
    if name == "orange":
        from .citrus import build
        from .citrus_skin import skin, check
        from .vesicles import relief

        if not path.exists():
            build(path)
        rind = assets / "skin_regular.npz"
        if not rind.exists():
            tet = skin(path)
            check(tet)
            np.savez(rind, tet=tet, asset_sha256=digest(path))
        vesicles = assets / "vesicles_v2.npz"
        if not vesicles.exists():
            relief(vesicles, count=291)
    else:
        if not path.exists():
            data = load_medit(require(name), name)
            if len(data["x"]) != ASSETS["meshes"][name]["points"]:
                raise ValueError("Mesh point count mismatch")
            tmp = path.with_suffix(f".{os.getpid()}.npz")
            np.savez(tmp, **data)
            tmp.replace(path)
        with np.load(path) as data:
            if str(data["source"]) != ASSETS["meshes"][name]["sha256"]:
                raise ValueError("Mesh source mismatch")
    return assets

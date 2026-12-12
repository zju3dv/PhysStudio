"""Write one Z-up, millimetre-scale OpenUSD animation per simulation."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, Vt

from .geometry import botanical
from .model import PRESETS

COLORS = dict(
    stem=(0.061, 0.156, 0.03),
    thorn=(0.146, 0.045, 0.016),
    pollen=(0.46, 0.095, 0.009),
    filament=(1, 0.79, 0.42),
    stigma=(0.24, 0.075, 0.016),
    pistil=(0.48, 0.61, 0.17),
)


def flatten(batches, field):
    return np.ascontiguousarray(
        np.concatenate([b[field].reshape(-1, b[field].shape[-1]) for b in batches]),
        dtype=np.float32,
    )


def face_indices(batches):
    faces = []
    offset = 0
    for points, _ in batches:
        k, n, m, _ = points.shape
        x = np.arange(k * n * m, dtype=np.int32).reshape(k, n, m)[:, :-1, :-1].ravel() + offset
        faces.append(np.stack((x, x + 1, x + m + 1, x + m), axis=1))
        offset += k * n * m
    return np.concatenate(faces)


def pigment(maps, name, attrs):
    with Image.open(maps / (name + ".png")) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    v, u = attrs[:, :2].T
    color = rgb[
        np.rint((1 - v) * (rgb.shape[0] - 1)).astype(int),
        np.rint(u * (rgb.shape[1] - 1)).astype(int),
    ]
    color = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    if name in ("rose", "dahlia"):
        tint = (0.83, 0.35, 0.47) if name == "rose" else (0.99, 1.4, 0.48)
        color *= 1 + attrs[:, 2:3] * (np.asarray(tint) - 1)
    return color


def export(sim, maps, dest):
    config = json.loads((sim / "config.json").read_text())
    state = dict(np.load(sim / "states.npz"))
    n = config["frames"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    stage = Usd.Stage.CreateInMemory()
    stage.SetFramesPerSecond(24)
    stage.SetTimeCodesPerSecond(24)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(n)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.001)
    root = "/" + config["case"].capitalize()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    meshes = {}
    base = {}
    for i in range(n):
        groups = botanical(config, state, i)
        for name, batches in groups.items():
            xyz = flatten(batches, 0)
            if i == 0:
                mesh = meshes[name] = UsdGeom.Mesh.Define(stage, root + "/" + name)
                faces = face_indices(batches)
                mesh.CreateFaceVertexCountsAttr(
                    Vt.IntArray.FromNumpy(np.full(len(faces), 4, np.int32))
                )
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreateSubdivisionSchemeAttr("none")
                if name in COLORS:
                    mesh.CreateDisplayColorPrimvar("constant").Set([COLORS[name]])
                else:
                    attrs = flatten(batches, 1)
                    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                    )
                    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(attrs[:, 1::-1])))
                    base[name] = pigment(maps, name, attrs)
                    colors = mesh.CreateDisplayColorPrimvar("vertex")
                    if name != "lily":
                        colors.Set(Vt.Vec3fArray.FromNumpy(base[name]))
            mesh = meshes[name]
            if name == "lily":
                g = flatten(batches, 1)[:, 3:4] ** 0.43
                values = (1 - g) * np.array([0.17, 0.28, 0.044], np.float32) + g * base[name]
                mesh.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(values), i + 1)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz), i + 1)
            bounds = np.stack((xyz.min(0), xyz.max(0)))
            mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds), i + 1)
    if not stage.GetRootLayer().Export(str(dest)):
        raise OSError(f"Could not export {dest}")
    stage = Usd.Stage.Open(str(dest))
    for name in meshes:
        mesh = UsdGeom.Mesh.Get(stage, root + "/" + name)
        assert mesh.GetPointsAttr().GetTimeSamples() == list(range(1, n + 1))
    for i in (0, n // 2, n - 1):
        for name, batches in botanical(config, state, i).items():
            mesh = UsdGeom.Mesh.Get(stage, root + "/" + name)
            np.testing.assert_array_equal(
                np.asarray(mesh.GetPointsAttr().Get(i + 1)), flatten(batches, 0)
            )
    print(dest, len(meshes), "meshes", n, "samples", dest.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("materials", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--case", nargs="+", choices=PRESETS, default=list(PRESETS))
    args = p.parse_args()
    for k in args.case:
        export(args.states / k, args.materials, args.dest / (k + ".usdc"))

"""Render only recorded NeDO frames in Blender 4.2+. Coordinates (x,y,z) -> (x,-z,y)."""

from pathlib import Path
import sys
import os
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio import SC, camera, interior, fittings, mesh, textile, aim
from garments import CASES, ease, motion
from rack import rack, build_clips
from lens import optics


def world(v):
    return np.ascontiguousarray(v[:, [0, 2, 1]] * np.array([1, -1, 1], "f"))


def configure(size, samples):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    SC.render.engine = "CYCLES"
    SC.render.use_persistent_data = True
    SC.render.image_settings.file_format = "PNG"
    SC.render.image_settings.color_mode = "RGB"
    SC.render.image_settings.compression = 8
    SC.render.resolution_x = SC.render.resolution_y = size
    SC.render.resolution_percentage = 100
    SC.render.fps = 24
    SC.cycles.samples = samples
    SC.cycles.max_bounces = 6
    SC.cycles.diffuse_bounces = 3
    SC.cycles.use_denoising = True
    SC.cycles.use_adaptive_sampling = True
    SC.cycles.adaptive_threshold = 0.015
    if os.environ.get("GARMENT_CPU") == "1":
        SC.cycles.device = "CPU"
        SC.cycles.denoiser = "OPENIMAGEDENOISE"
    else:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type == "OPTIX"
        if not any(d.use for d in prefs.devices):
            raise RuntimeError(
                "No OptiX GPU. GARMENT_CPU=1 is available for local preview."
            )
        SC.cycles.device = "GPU"
        SC.cycles.denoiser = "OPTIX"
    SC.view_settings.view_transform = "AgX"
    SC.view_settings.look = "AgX - Medium High Contrast"
    SC.world.use_nodes = True
    bg = SC.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.84, 0.889, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 0.205


def main(case, root, start, end, res, spp):
    assert case in CASES
    configure(res, spp)
    with np.load(root / "states.npz", allow_pickle=False) as z:
        if z["case"].item() != case:
            raise ValueError("Wrong rollout for case")
        x, faces, tags = z["positions"], z["faces"], z["tags"]
        body, bf = z["body_positions"], z["body_faces"]
    assert 0 <= start < end <= len(x)
    select = os.getenv("STILLS", "").strip()
    frames = range(start, end)
    if select:
        frames = sorted(set(map(int, select.split(","))).intersection(frames))
    out = root / "frames"
    out.mkdir(parents=True, exist_ok=True)
    wood, brass, pecan = interior(case)
    pants = case == "trousers"
    folding = case == "fold"
    if not folding:
        support = mesh(world(body[0]), bf, wood if pants else pecan)
        if not pants and len(body[0]) > 1560:
            support.data.materials.append(brass)
            for p in support.data.polygons:
                if p.vertices[0] >= 1560:
                    p.material_index = 1
        if pants:
            rack(wood, brass, pecan)
            handles = build_clips(tags, x[0], brass)
            hardware = []
        else:
            hardware = fittings(case, wood, brass, pecan)
    cloth = mesh(world(x[0]), faces, textile(case))
    uv = cloth.data.uv_layers.new(name="Cut pattern")
    coords = tags[:, :2].astype("f") / np.array([34, 82] if pants else [64, 54], "f")
    coords[:, 0] += 0.5
    uv.data.foreach_set("uv", coords[faces].ravel())
    smooth = cloth.modifiers.new("Knit surface", "SUBSURF")
    smooth.levels = smooth.render_levels = 2
    smooth.uv_smooth = "PRESERVE_BOUNDARIES"
    solid = cloth.modifiers.new("Fabric gauge", "SOLIDIFY")
    solid.thickness = 0.00152 if pants else 0.00122
    solid.offset = 0
    if folding:
        cam = camera((0.105, -1.14, 2.22), (0, 0.012, 0.015), 1.073)
    elif pants:
        cam = camera((1.375, -1.92, 1.254), (0, 0, 0.603), 1.13)
    else:
        cam = camera((0.575, -2.565, 0.972), (0, 0, 0.402), 1.15)
    home = cam.location.copy()
    focal = cam.data.lens
    for frame in frames:
        SC.frame_set(frame)
        cloth.data.vertices.foreach_set("co", world(x[frame]).ravel())
        cloth.data.update()
        if folding:
            u = ease(frame, 58, 190)
            cam.location = home + Vector((0, 0.154 * u, 0))
            cam.data.lens = focal * (1 + 0.58 * u)
        else:
            support.data.vertices.foreach_set("co", world(body[frame]).ravel())
            support.data.update()
            shift = Vector(world(body[frame, :1] - body[0, :1] + motion(case, 0))[0])
            for ob, loc in hardware:
                ob.location = loc + shift
            if pants:
                handles(frame)
                height, width, delta = optics(frame)
                focus = Vector((0, 0, height))
                cam.location = focus + Vector(delta)
                aim(cam, focus)
                cam.data.dof.focus_distance = (cam.location - focus).length
                cam.data.lens = 36 * Vector(delta).length / width
            else:
                cam.location = home + Vector(
                    (0.51 * shift.x, 0, 0.77 * (shift.z + 0.095) - 0.052)
                )
        SC.render.filepath = str(out / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    case, folder, *params = sys.argv[sys.argv.index("--") + 1 :]
    main(case, Path(folder).resolve(), *map(int, params))

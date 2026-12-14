"""Generate a sealed Suzanne using Blender's built-in primitive and voxel remesher.

Run with Blender in background mode. Coordinates are right-handed, Y up, +Z front.
"""
from pathlib import Path
import json
import sys

import bpy
import bmesh
import numpy as np


def report(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    counts = dict(
        vertices=len(bm.verts),
        faces=len(bm.faces),
        boundary=sum(e.is_boundary for e in bm.edges),
        nonmanifold=sum(not e.is_manifold for e in bm.edges),
        volume=bm.calc_volume(signed=True),
    )
    bm.free()
    print(counts, flush=True)
    return counts


def surface(directory):
    directory.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.object
    meta = dict(
        blender=bpy.app.version_string,
        source="mesh.primitive_monkey_add",
        input=report(obj.data),
        voxel=0.015,
    )
    sub = obj.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)
    meta["subdivision"] = report(obj.data)
    # The built-in mesh has separate open rims around both eyes. Join
    # corresponding rims before remeshing to retain the eyelids and sockets.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    boundary = {e for e in bm.edges if e.is_boundary}
    rings = []
    while boundary:
        todo = [boundary.pop()]
        ring = []
        while todo:
            e = todo.pop()
            ring.append(e)
            for v in e.verts:
                for e2 in v.link_edges:
                    if e2 in boundary:
                        todo.append(e2)
                        boundary.remove(e2)
        rings.append(ring)
    print("Boundary cycles", [len(r) for r in rings], flush=True)
    for s in (-1, 1):
        group = [r for r in rings if sum(e.verts[0].co.x for e in r) * s > 0.0]
        if len(group) == 2:
            bmesh.ops.bridge_loops(bm, edges=group[0] + group[1])
    open_edges = [e for e in bm.edges if e.is_boundary]
    if open_edges:
        bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    meta["repaired"] = report(obj.data)
    obj.data.remesh_voxel_size = meta["voxel"]
    obj.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    smooth = obj.modifiers.new("Polished surface", "SMOOTH")
    smooth.factor = 0.68
    smooth.iterations = 4
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    m = obj.data
    meta["output"] = report(m)
    if meta["output"]["nonmanifold"] or meta["output"]["volume"] <= 0:
        raise ValueError("Invalid solid")
    m.calc_loop_triangles()
    v = np.empty(3 * len(m.vertices), dtype="f")
    n = np.empty_like(v)
    t = np.empty(3 * len(m.loop_triangles), dtype="i")
    m.vertices.foreach_get("co", v)
    m.vertices.foreach_get("normal", n)
    m.loop_triangles.foreach_get("vertices", t)
    x = v.reshape(-1, 3)[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype="f")
    norm = n.reshape(-1, 3)[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype="f")
    meta["extents"] = (x.max(0) - x.min(0)).tolist()
    # Unit total ear-to-ear width. Scale and pose belong to the scene.
    x -= 0.5 * (x.max(0) + x.min(0))
    x /= meta["extents"][0]
    np.savez(
        directory / "suzanne.npz",
        xyz=np.ascontiguousarray(x),
        normals=np.ascontiguousarray(norm),
        faces=t.reshape(-1, 3),
    )
    (directory / "asset.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    surface(Path(sys.argv[sys.argv.index("--") + 1]))

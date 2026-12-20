"""Cycles studio. Read-only simulation caches, globally indexed camera and fresh frames."""

import json
import math
import sys
import time
from math import cos, pi, sin, tau
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1 :]
root = Path(args[0]).resolve()
out = Path(args[1]).resolve()
W = int(args[2])
spp = int(args[3])
scene_id = args[4]
frames = range(int(args[5]))
start = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "OPTIX"
p.refresh_devices()
for dev in p.devices:
    dev.use = dev.type == "OPTIX"
assert any(x.use for x in p.devices)
sc.render.use_persistent_data = True
cc = sc.cycles
cc.device = "GPU"
cc.samples = spp
cc.use_adaptive_sampling = False
cc.use_denoising = True
cc.denoiser = "OPENIMAGEDENOISE"
cc.denoising_input_passes = "RGB_ALBEDO_NORMAL"
if hasattr(cc, "denoising_use_gpu"):
    cc.denoising_use_gpu = True
cc.seed = 631
cc.use_animated_seed = False
cc.max_bounces = 5
cc.glossy_bounces = 3
cc.diffuse_bounces = 2
cc.caustics_reflective = False
cc.caustics_refractive = False
cc.sample_clamp_indirect = 2.5
cc.filter_width = 1.36
sc.render.resolution_percentage = 100
sc.render.resolution_x = W
sc.render.resolution_y = W
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 9
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.38
sc.world = bpy.data.worlds.new("Dark studio")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (
    0.063,
    0.081,
    0.126,
    1,
)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.43


def mat(name, color, metal=0.0, rough=0.38, noise=0.0, bump=0.0, emit=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes.get("Principled BSDF")
    for key, val in [
        ("Base Color", (*color, 1)),
        ("Metallic", metal),
        ("Roughness", rough),
        ("Coat Weight", coat),
        ("Coat Roughness", 0.18),
    ]:
        bs.inputs[key].default_value = val
    if emit:
        bs.inputs["Emission Color"].default_value = (*color, 1)
        bs.inputs["Emission Strength"].default_value = emit
    if noise:
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise
        tex.inputs["Detail"].default_value = 3
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        e = ramp.color_ramp.elements
        for i, u in enumerate([0.57, 1.4]):
            e[i].position = 0.25 + 0.5 * i
            e[i].color = (rough * u,) * 3 + (1.0,)
        nt.links.new(tex.outputs["Fac"], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], bs.inputs["Roughness"])
        if bump:
            t = nt.nodes.new("ShaderNodeBump")
            t.inputs["Strength"].default_value = 0.16
            t.inputs["Distance"].default_value = bump
            nt.links.new(tex.outputs["Fac"], t.inputs["Height"])
            nt.links.new(t.outputs[0], bs.inputs["Normal"])
    return m


steel = mat("Turned nickel steel", (0.38, 0.415, 0.45), 0.92, 0.27, 155, 0.003)
chrome = mat("Hard chrome", (0.68, 0.73, 0.76), 0.97, 0.17, 90, 0.001)
dark = mat("Blackened alloy", (0.058, 0.077, 0.096), 0.8, 0.31, 58, 0.004)
iron = mat("Machined bed", (0.178, 0.208, 0.232), 0.82, 0.355, 130, 0.001)
rubber = mat("Oil seal", (0.012, 0.017, 0.022), 0.07, 0.48, 47, 0.006)
paint = mat("Saffron enamel", (0.94, 0.31, 0.012), 0.43, 0.246, 88, 0.003, coat=0.3)
lamp = mat("Strip light", (0.76, 0.91, 1), emit=7)
amber = mat("Run light", (1, 0.24, 0.025), emit=4)
black = mat("Powder coat", (0.018, 0.029, 0.047), 0.58, 0.325, 46, 0.003)
brass = mat("Phosphor bronze", (0.76, 0.373, 0.09), 0.87, 0.25)


def mesh(name, v, f, m, smooth=False):
    geom = bpy.data.meshes.new(name)
    geom.from_pydata(v, [], f)
    geom.update()
    obj = bpy.data.objects.new(name, geom)
    sc.collection.objects.link(obj)
    geom.materials.append(m)
    if smooth:
        geom.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    return obj


def finish(o, name, m, bev=0, parent=None):
    o.name = name
    o.data.materials.append(m)
    if parent:
        o.parent = parent
    if bev:
        mod = o.modifiers.new("Milled bevel", "BEVEL")
        mod.width = bev
        mod.segments = 3
        mod.harden_normals = True
        o.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return o


def cyl(name, r, z, height, m, bevel=0.012, x=0, y=0, parent=None, n=144):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=n, radius=r, depth=height, location=(x, y, z)
    )
    o = bpy.context.object
    for f in o.data.polygons:
        f.use_smooth = len(f.vertices) == 4
    return finish(o, name, m, min(bevel, height * 0.42), parent)


def box(name, xyz, size, m, bevel=0.01, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz)
    o = bpy.context.object
    for v in o.data.vertices:
        v.co = Vector(tuple(v.co[i] * size[i] for i in range(3)))
    return finish(o, name, m, bevel, parent)


def ring(r, z, t, m, parent=None, x=0, y=0):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=r,
        minor_radius=t,
        major_segments=144,
        minor_segments=8,
        location=(x, y, z),
    )
    o = bpy.context.object
    for f in o.data.polygons:
        f.use_smooth = True
    return finish(o, "Lathe line", m, 0, parent)


def bolt(x, y, z, r=0.105, parent=None):
    cyl("Socket recess", r, z, 0.016, rubber, 0.003, x, y, parent, 32)
    cyl("Fastener", r * 0.865, z + 0.008, 0.024, steel, 0.006, x, y, parent, 32)
    cyl("Allen socket", r * 0.45, z + 0.021, 0.002, dark, 0, x, y, parent, 6)


def area(xyz, look, power, width, height, rgb):
    light = bpy.data.lights.new("Stripbox", "AREA")
    light.shape = "RECTANGLE"
    light.energy = power
    light.size = width
    light.size_y = height
    light.color = rgb
    o = bpy.data.objects.new("Stripbox", light)
    sc.collection.objects.link(o)
    o.location = xyz
    o.rotation_euler = (Vector(look) - Vector(xyz)).to_track_quat("-Z", "Y").to_euler()


def empty(name):
    o = bpy.data.objects.new(name, None)
    sc.collection.objects.link(o)
    return o


ram = empty("Hydraulic ram")
cyl("Bed", 3.31, -0.26, 0.52, iron, 0.065)
cyl("Chassis", 3.22, -0.70, 0.415, black, 0.055)
cyl("Plinth", 3.43, -1.08, 0.42, dark, 0.08)
for z, r, t, m in [
    (-0.092, 3.303, 0.012, chrome),
    (-0.32, 3.31, 0.01, dark),
    (-0.36, 3.31, 0.009, steel),
    (-0.48, 3.29, 0.017, rubber),
    (-0.64, 3.216, 0.016, paint),
]:
    ring(r, z, t, m)
for r in [2.21, 2.242, 2.52, 2.94, 3.125, 3.148]:
    ring(r, -0.0035, 0.006, dark)
for i in range(16):
    t = i * tau / 16 + 0.095
    bolt(2.734 * cos(t), 2.734 * sin(t), 0.001, 0.145)
for i in range(96):
    a = i * tau / 96
    r = 3.045
    box(
        "Scribed bed",
        (r * cos(a), r * sin(a), 0.0005),
        (0.12 if i % 4 == 0 else 0.055, 0.011, 0.002),
        steel,
        0,
    ).rotation_euler.z = a
for r, z, h, m, bv in [
    (2.11, 0.255, 0.51, steel, 0.042),
    (2.04, 0.578, 0.145, dark, 0.019),
    (2.14, 0.816, 0.34, paint, 0.035),
    (2.08, 1.036, 0.108, black, 0.023),
    (1.65, 1.22, 0.31, steel, 0.03),
    (1.415, 1.466, 0.194, dark, 0.034),
    (1.17, 3.32, 3.65, chrome, 0.022),
]:
    cyl("Hydraulic tool", r, z, h, m, bv, parent=ram)
for z, r, t, m in [
    (0.094, 2.109, 0.009, dark),
    (0.121, 2.11, 0.005, chrome),
    (0.404, 2.11, 0.007, dark),
    (0.44, 2.108, 0.006, chrome),
    (0.577, 2.04, 0.013, brass),
    (0.994, 2.066, 0.018, rubber),
    (1.42, 1.416, 0.012, brass),
]:
    ring(r, z, t, m, ram)
# Inlaid diagonal bands on the guard collar.
for i in range(32):
    t = tau * i / 32
    v = []
    for j in range(10):
        for z in [0.689, 0.943]:
            a = t + 0.098 * j / 9 + (z - 0.69) * 0.32
            v.append((2.150 * cos(a), 2.150 * sin(a), z))
    obj = mesh(
        "Guard stripes",
        v,
        [(j, j + 2, j + 3, j + 1) for j in range(0, 18, 2)],
        rubber,
        True,
    )
    obj.parent = ram
for sign in [-1, 1]:
    x = 3.02 * sign
    cyl("Guide column", 0.245, 2.4, 7.6, chrome, 0.02, x, 1.99)
    for z in [0.2, 4.58]:
        cyl("Guide housing", 0.386, z, 0.69, dark, 0.038, x, 1.99)
        cyl("Wiper", 0.355, z + 0.343, 0.072, brass, 0.009, x, 1.99)
    box("Side upright", (4.08 * sign, 2.9, 1.8), (0.82, 1.3, 9), black, 0.06)
    box(
        "Inspection light", (3.58 * sign, 2.35, 1.68), (0.045, 0.051, 3.84), lamp, 0.014
    )
    box("Side panel", (4.9 * sign, 4, 2), (3, 0.5, 8), dark, 0.05)
box("Rear panel", (0, 6, 1), (24, 0.2, 17), black, 0.02)
for i in range(-14, 15):
    box("Rib", (i * 0.65, 5.84, 2), (0.029, 0.13, 13), dark, 0.004)
for i in [-1, 1]:
    for k in range(2):
        box(
            "Sidelight",
            (i * (2.1 + 0.128 * k), 5.67, 1.68),
            (0.034, 0.023, 5),
            lamp if not k else steel,
            0.002,
        )
    box("Indicator", (i * 2.96, 4.6, 0.854), (0.16, 0.21, 1.25), black, 0.035)
    for j in range(6):
        box(
            "Pilot light",
            (i * 2.96, 4.48, 0.395 + 0.174 * j),
            (0.082, 0.02, 0.036),
            amber if j < 3 else steel,
            0.007,
        )
for i in range(5):
    box("Rear grille", (0, 5.21, -0.4 + i * 0.24), (8, 0.2, 0.064), dark, 0.008)
area((-4.7, -3.4, 5.6), (0, 0, 1), 710, 3.6, 4.2, (1, 0.85, 0.69))
area((4.4, -2.5, 3.1), (0, 0, 0.85), 555, 1.6, 4.7, (0.69, 0.83, 1))
area((1, 3.3, 4), (0, 0, 1), 920, 4.1, 1.1, (0.78, 0.91, 1))
area((-3, 1.02, 1.95), (0, 0, 0.9), 152, 0.44, 3.05, (1, 0.56, 0.29))
area((-0.8, -6.5, 1.54), (0, 0, 1.1), 185, 3.4, 2.4, (0.9, 0.96, 1))
camera = bpy.data.cameras.new("Macro prime")
cam = bpy.data.objects.new("Camera", camera)
sc.collection.objects.link(cam)
sc.camera = cam
camera.lens = 61
camera.sensor_width = 36
camera.dof.use_dof = True
camera.dof.aperture_fstop = 0.68
camera.clip_start = 0.01
camera.clip_end = 80


def rebuild(o, v):
    o.data.vertices.foreach_set("co", np.asarray(v, dtype="f").ravel())
    o.data.update()


def copper(data):
    alloy = mat("Rolled copper", (0.88, 0.259, 0.104), 0.91, 0.237, 120, 0.0025)
    cut = mat("Sheared edge", (0.89, 0.316, 0.111), 0.91, 0.235, 151, 0.0035)
    e = data["edges"]
    L = int(data["layers"][0])
    frames = data["p"].reshape(len(data["gap"]), L, -1, 3)
    # Continuous wall strips traced between degree-three junctions.
    paths = e.reshape(-1, 4, 2)
    strip_ids = np.concatenate([paths[:, :, 0], paths[:, 3:, 1]], 1)

    def coords(f):
        A = frames[f][:, strip_ids, :].transpose(1, 0, 2, 3)
        u = np.gradient(A, axis=2)
        v = np.gradient(A, axis=1)
        N = np.cross(u, v)
        N /= np.maximum(1.0e-9, np.linalg.norm(N, axis=-1, keepdims=True))
        q = np.stack([A - 0.0295 * N, A + 0.0295 * N], axis=1)
        return q.reshape(-1, 3)

    faces = []
    edge = []
    for a in range(len(strip_ids)):

        def idx(s, y, j):
            return ((2 * a + s) * L + y) * 5 + j

        for y in range(L - 1):
            for j in range(4):
                for s in [0, 1]:
                    q = (
                        idx(s, y, j),
                        idx(s, y, j + 1),
                        idx(s, y + 1, j + 1),
                        idx(s, y + 1, j),
                    )
                    faces.append(q if s else q[::-1])
                    edge.append(0)
            for j in [0, 4]:
                q = (idx(0, y, j), idx(0, y + 1, j), idx(1, y + 1, j), idx(1, y, j))
                faces.append(q if j else q[::-1])
                edge.append(0)
        for y in [0, L - 1]:
            for j in range(4):
                q = (idx(0, y, j), idx(1, y, j), idx(1, y, j + 1), idx(0, y, j + 1))
                faces.append(q if not y else q[::-1])
                edge.append(1)
    o = mesh("Crush core", coords(0), faces, alloy)
    o.data.materials.append(cut)
    o.data.polygons.foreach_set("material_index", np.array(edge, "i"))
    mod = o.modifiers.new("Rolled corners", "BEVEL")
    mod.width = 0.0055
    mod.segments = 2
    mod.angle_limit = 0.72
    o.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return lambda f: rebuild(o, coords(f))


def graphic(m, name):
    nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(root / name))
    tex.interpolation = "Linear"
    nt.links.new(tex.outputs[0], nt.nodes.get("Principled BSDF").inputs["Base Color"])


def porcelain(data):
    glaze = mat(
        "Fired underglaze", (0.81, 0.85, 0.82), 0.06, 0.174, 83, 0.002, coat=0.39
    )
    graphic(glaze, "glaze.png")
    bisque = mat("Broken porcelain", (0.77, 0.74, 0.645), 0, 0.6, 88, 0.005)
    inside = mat("Interior slip", (0.72, 0.78, 0.75), 0.02, 0.26)
    gold = mat("Gilt lip", (0.91, 0.52, 0.145), 0.89, 0.21)
    c = data["cells"]
    cnt = data["counts"]
    coords = data["uv"]
    # Use complete shard-local vertices and a continuous cylindrical artwork chart.
    a = 0
    faces = []
    mats = []
    uv = []
    indices = []
    for i, k in enumerate(cnt):
        k = int(k)
        ids = list(range(2 * a, 2 * a + k))
        poly = coords[a : a + k]
        if (
            poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)
        ).sum() < 0:
            ids.reverse()
        faces.extend([ids, [j + k for j in ids[::-1]]])
        mats.extend([0, 2])
        for j, J in zip(ids, ids[1:] + ids[:1]):
            faces.append((j, j + k, J + k, J))
            mats.append(3 if min(poly[j - 2 * a, 1], poly[J - 2 * a, 1]) > 2.38 else 1)
        a += k
        uv.extend(np.vstack([poly, poly]))
        indices.extend([i] * k * 2)
    o = mesh("Porcelain", c, faces, glaze)
    for m in (bisque, inside, gold):
        o.data.materials.append(m)
    o.data.polygons.foreach_set("material_index", np.array(mats, "i"))
    layer = o.data.uv_layers.new()
    uv = np.array(uv) / np.array([tau, 2.39])
    layer.data.foreach_set(
        "uv", np.asarray(uv[[lp.vertex_index for lp in o.data.loops]], "f").ravel()
    )
    pose = data["pose"]
    indices = np.array(indices)
    ids = np.array([lp.vertex_index for lp in o.data.loops])
    use = np.repeat(np.array(mats) == 0, [len(f) for f in faces])
    theta = uv[:, 0] * tau
    z = uv[:, 1] * 2.39
    dz = np.interp(
        z,
        [0, 0.09, 0.31, 0.83, 1.24, 1.61, 1.93, 2.08, 2.26, 2.39],
        [0, 0.25, 0.69, 0, -0.31, -0.76, -0.52, 0, 0.37, 0.75],
    )
    normals = np.stack([np.cos(theta), np.sin(theta), -dz], 1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    o.data.polygons.foreach_set("use_smooth", np.array(mats) == 0)

    def update(f):
        p = pose[f][indices]
        v = p[:, 3:6]
        q = 2 * np.cross(v, c)
        rebuild(o, c + p[:, 6:7] * q + np.cross(v, q) + p[:, :3])
        rn = 2 * np.cross(v, normals)
        ns = (normals + p[:, 6:7] * rn + np.cross(v, rn))[ids]
        ns[~use] = 0
        o.data.normals_split_custom_set(ns.tolist())

    return update


def can(data):
    red = mat("Red lacquer", (0.69, 0.002, 0.01), 0.23, 0.228, 165, 0.0007, coat=0.37)
    graphic(red, "wrap.png")
    Al = mat("Raw aluminium", (0.72, 0.74, 0.76), 0.89, 0.29, 267, 0.001)
    Al2 = mat("Dull aluminium", (0.4, 0.42, 0.45), 0.84, 0.255, 112, 0.0008)
    lid = empty("Ring pull assembly")
    foot = empty("Base chime")
    cyl("Top end", 0.667, 0.038, 0.053, Al, 0.016, parent=lid)
    ring(0.665, 0.055, 0.026, chrome, lid)
    ring(0.61, 0.064, 0.008, Al2, lid)
    ring(0.575, 0.064, 0.009, steel, lid)
    cyl("Lid well", 0.568, 0.059, 0.014, Al, 0.006, parent=lid)
    ring(0.547, 0.065, 0.004, dark, lid)
    cyl("Neck", 0.667, 0.008, 0.042, Al, 0.009, parent=lid)
    ring(0.692, -0.05, 0.028, chrome, foot)
    cyl("Base plate", 0.697, -0.027, 0.05, Al2, 0.024, parent=foot)
    ring(0.587, -0.049, 0.012, Al, foot)

    def ellipse(x, y, z, a, b, m, par):
        ob = cyl("Tab", 1, z, 0.007, m, 0.002, x, y, par, 72)
        ob.scale.x = a
        ob.scale.y = b
        return ob

    ellipse(0, -0.29, 0.069, 0.211, 0.202, rubber, lid)
    ellipse(0, -0.288, 0.073, 0.193, 0.184, black, lid)
    # Stamped finger loop with an open middle.
    v = []
    faces = []
    for i in range(80):
        u = tau * i / 80
        for a, b, y, z in [
            (0.157, 0.308, 0.125, 0.071),
            (0.157, 0.308, 0.125, 0.079),
            (0.096, 0.112, 0.244, 0.079),
            (0.096, 0.112, 0.244, 0.071),
        ]:
            v.append((a * cos(u), y + sin(u) * b, z))
    for i in range(80):
        for j in range(4):
            faces.append(
                (
                    4 * i + j,
                    4 * ((i + 1) % 80) + j,
                    4 * ((i + 1) % 80) + (j + 1) % 4,
                    4 * i + (j + 1) % 4,
                )
            )
    tab = mesh("Stay-on tab", v, faces, chrome)
    tab.parent = lid
    cyl("Rivet", 0.044, 0.077, 0.008, steel, 0.003, parent=lid)
    p = data["p"]
    _, L, M, _ = p.shape
    faces = []
    uv = []
    for i in range(L - 1):
        for j in range(M):
            indices = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            faces.append(tuple(a * M + b % M for a, b in indices))
            uv.extend([(b / M, a / (L - 1)) for a, b in indices])
    o = mesh("Printed aluminium shell", p[0].reshape(-1, 3), faces, red, True)
    o.data.materials.append(Al)
    o.data.polygons.foreach_set(
        "material_index",
        np.asarray(
            [int(i < 1 or i >= L - 2) for i in range(L - 1) for j in range(M)], "i"
        ),
    )
    o.data.uv_layers.new().data.foreach_set("uv", np.array(uv, "f").ravel())
    surf = o.modifiers.new("Smooth folds", "SUBSURF")
    surf.levels = 1
    surf.render_levels = 2
    thickness = o.modifiers.new("Sheet", "SOLIDIFY")
    thickness.thickness = 0.003

    def update(f):
        rebuild(o, p[f])
        lid.location = p[f, -1].mean(0)
        foot.location = p[f, 0].mean(0)

    return update


def render(case):
    track = out / case
    track.mkdir(parents=True, exist_ok=True)
    before = set(sc.objects)
    state = dict(np.load(root / case / "state.npz"))
    update = {"can": can, "copper": copper, "porcelain": porcelain}[case](state)
    meta = []
    for f in frames:
        filepath = track / ("%04d.png" % f)
        if filepath.exists():
            continue
        t = f / 179
        h = state["gap"][f]
        ram.location.z = h
        update(f)
        sel = {"porcelain": (24, -24), "copper": (-32, 16), "can": (-21, 18)}[case]
        az = math.radians(
            sel[0] + (sel[1] - sel[0]) * (0.25 * t + 0.75 * (0.5 - 0.5 * cos(pi * t)))
        )
        descend = np.clip((3.03 - h) / 2.7, 0, 1)
        end = max(0, (t - 0.7) / 0.3)
        end = end * end * (3 - 2 * end)
        center = 1.355 - 0.92 * descend
        center -= end * 0.53
        elev = math.radians(
            6.8 + 2.3 * sin(t * tau) + end * (20 if case != "copper" else 11)
        )
        dist = 8.45 - 0.80 * sin(pi * t) + 0.52 * end
        if case == "porcelain":
            dist += 0.50 * descend
        if case == "can":
            dist -= 0.48 + 0.86 * descend + 0.36 * end
        cam.location = (
            dist * sin(az) * cos(elev),
            -dist * cos(az) * cos(elev),
            center + dist * sin(elev),
        )
        cam.rotation_euler = (
            (Vector((0, 0, center)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        )
        camera.dof.focus_distance = dist - 0.54
        camera.dof.aperture_fstop = 1.02
        sc.render.filepath = str(filepath)
        bpy.ops.render.render(write_still=True)
        print("FRAME", case, f, round(time.time() - start, 2), flush=True)
        meta.append([f, list(cam.location), list(cam.rotation_euler), h])
    (track / ("shot_%04d.json" % frames[0])).write_text(
        json.dumps(
            dict(
                width=W,
                samples=spp,
                device="OptiX",
                version=bpy.app.version_string,
                camera=meta,
            )
        )
    )
    for o in set(sc.objects) - before:
        bpy.data.objects.remove(o, do_unlink=True)


render(scene_id)

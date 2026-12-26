"""Cycles renderer for NeDO pillow rollouts. Geometry is updated directly from saved samples."""

import os
from pathlib import Path
import sys
import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pillow_asset import PATTERNS, Asset

SC = bpy.context.scene


def world(v):
    return np.ascontiguousarray(v[..., [0, 2, 1]] * [1, -1, 1], dtype=np.float32)


def color(value):
    return tuple(
        ((int(value[i : i + 2], 16) / 255.0 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)
    ) + (1.0,)


def settings(size, samples, cpu):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    SC.render.engine = "CYCLES"
    if not cpu:
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "OPTIX"
        pref.get_devices()
        devices = []
        for dev in pref.devices:
            dev.use = dev.type == "OPTIX"
            if dev.use:
                devices.append(dev.name)
        if not devices:
            raise RuntimeError("No OptiX GPU found")
        print("OptiX", devices, flush=True)
        SC.cycles.device = "GPU"
        SC.cycles.denoiser = "OPTIX"
        if hasattr(SC.cycles, "denoising_use_gpu"):
            SC.cycles.denoising_use_gpu = True
    else:
        SC.cycles.device = "CPU"
        SC.cycles.denoiser = "OPENIMAGEDENOISE"
    SC.cycles.use_denoising = True
    SC.cycles.samples = samples
    SC.cycles.use_adaptive_sampling = True
    SC.cycles.adaptive_threshold = 0.018
    SC.cycles.max_bounces = 5
    SC.cycles.diffuse_bounces = 3
    SC.cycles.glossy_bounces = 2
    SC.cycles.use_animated_seed = False
    SC.render.use_persistent_data = True
    SC.render.image_settings.file_format = "PNG"
    SC.render.image_settings.color_mode = "RGB"
    SC.render.image_settings.compression = 8
    SC.render.resolution_x = SC.render.resolution_y = size
    SC.render.resolution_percentage = 100
    SC.render.fps = 24
    SC.view_settings.view_transform = "AgX"
    SC.view_settings.look = "AgX - Medium High Contrast"
    SC.world.use_nodes = True
    bg = SC.world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.76, 0.84, 1.0, 1.0)
    bg.inputs[1].default_value = 0.25


def fabric(name, tint, mode="plain", rough=0.79):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    bs = nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Base Color"].default_value = color(tint)
    if mode == "plain":
        return material
    tex = nodes.new("ShaderNodeTexCoord")
    coord = tex.outputs["UV" if mode == "cover" else "Object"]
    if mode == "insert":
        reference = nodes.new("ShaderNodeAttribute")
        reference.attribute_name = "CottonUV"
        coord = reference.outputs["Vector"]
    bs.inputs["Sheen Weight"].default_value = 0.10 if mode != "oak" else 0.0
    bs.inputs["Sheen Roughness"].default_value = 0.67

    def noise(rate, detail, axis):
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY"
        link(coord, scale.inputs[0])
        scale.inputs[1].default_value = axis
        n = nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = rate
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = 0.63
        link(scale.outputs[0], n.inputs["Vector"])
        return n.outputs[0]

    if mode == "oak":
        slubs = noise(42, 4.0, (0.08, 2.5, 4.0))
        grain = noise(500, 2.0, (0.06, 1.0, 1.0))
    else:
        slubs = noise(100, 3.0, (1.2, 0.13, 1.0))
        grain = noise(760, 1.5, (1.0, 1.0, 1.0))
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.52 if mode == "oak" else 0.30
    mix.inputs[1].default_value = color(tint)
    link(slubs, mix.inputs[2])
    if mode == "insert":
        satin = nodes.new("ShaderNodeTexWave")
        satin.inputs["Scale"].default_value = 15.0
        link(coord, satin.inputs["Vector"])
        tone = nodes.new("ShaderNodeMixRGB")
        tone.inputs[1].default_value = color("f0e5cf")
        tone.inputs[2].default_value = color("fffcf3")
        link(satin.outputs["Fac"], tone.inputs[0])
        link(tone.outputs[0], mix.inputs[1])
    if mode == "cover":
        motif = nodes.new("ShaderNodeTexImage")
        motif.image = textile_print(CASE)
        motif.extension = "EXTEND"
        link(coord, motif.inputs[0])
        link(motif.outputs[0], mix.inputs[1])
    link(mix.outputs[0], bs.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    link(grain, bump.inputs["Height"])
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.00052 if mode != "oak" else 0.00013
    link(bump.outputs["Normal"], bs.inputs["Normal"])
    return material


def textile_print(case):
    # Woven repeats in material coordinates. U measures from the finished mouth.
    w, h = 2048, 1280
    u, v = (
        (np.arange(w, dtype="f") + 0.5)[None, :] / w,
        (np.arange(h, dtype="f") + 0.5)[:, None] / h,
    )
    x = u * PATTERNS[case].cut
    rgb = np.ones((h, w, 4), np.float32)

    def lay(mask, swatch):
        rgb[np.broadcast_to(mask, (h, w))] = color(swatch)

    if case == "sleeve":
        lay(True, "527c71")
        y = abs((v * 17) % 1 - 0.5)
        lay(y < 0.071, "8fa697")
        lay(y < 0.029, "e9dab7")
        lay(abs(y - 0.132) < 0.017, "aac0ab")
        lay(x < 0.047, "40675f")
        lay(abs(x - 0.043) < 0.0017, "dbc598")
        lay(abs(x - 0.038) < 0.00065, "dccda6")
        lay(x < 0.003, "be9965")
    elif case == "cushion":
        lay(True, "ae502e")
        dx, dy = abs((x / 0.077) % 1 - 0.5), abs((v * 8) % 1 - 0.5)
        d = np.round(dx * 24) + np.round(dy * 24)
        lay((d >= 9) & (d <= 15), "bd603b")
        lay((d == 8) | (d == 16), "944429")
        lay((d == 10) | (d == 14), "df9664")
        lay((d <= 3) | (d >= 21), "e9b780")
        lay((d <= 1) | (d >= 23), "783823")
        lay(x < 0.038, "91442b")
        lay((abs(x - 0.032) < 0.0015) | (abs(x - 0.026) < 0.0008), "e5ae77")
        lay(x < 0.003, "683520")
    else:
        lay(True, "294461")
        lay((x < 0.136) | (x > 0.797), "263954")
        for center in (0.147, 0.18, 0.756, 0.789):
            lay(abs(x - center) < 0.005, "c7a56f")
            lay(abs(x - center) < 0.0025, "eddfb7")
            lay(abs(abs(x - center) - 0.010) < 0.0014, "c3ab82")
        lay(abs(x - 0.025) < 0.002, "d9af71")
        lay(x < 0.004, "b29366")
    # Yarn-scale alternating pick and warp variations, locked to the pattern pieces.
    pick = (
        1
        + 0.044 * np.cos(np.pi * np.arange(h))[:, None]
        + 0.033 * np.cos(np.pi * np.arange(w))[None, :]
    )
    rgb[:, :, :3] *= pick[:, :, None]
    im = bpy.data.images.new(case + " weave", width=w, height=h, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(rgb.ravel())
    im.update()
    return im


def mesh(name, points, polys, mat, smooth=True):
    data = bpy.data.meshes.new(name)
    data.from_pydata(points.tolist(), [], polys.tolist())
    data.update()
    obj = bpy.data.objects.new(name, data)
    SC.collection.objects.link(obj)
    data.materials.append(mat)
    if smooth:
        data.polygons.foreach_set(
            "use_smooth", np.ones(len(data.polygons), dtype=np.bool_)
        )
    return obj


def update(obj, points):
    obj.data.vertices.foreach_set("co", np.ascontiguousarray(points, dtype="f").ravel())
    obj.data.update()


def cord(name, points, radius, mat, closed=False):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    data.bevel_resolution = 2
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    spline.use_cyclic_u = closed
    obj = bpy.data.objects.new(name, data)
    SC.collection.objects.link(obj)
    obj.data.materials.append(mat)
    move_cord(obj, points)
    return obj


def move_cord(obj, points):
    spline = obj.data.splines[0]
    pts = np.asarray(points, dtype="f").copy()
    if len(pts) > 2:
        inner = slice(None) if spline.use_cyclic_u else slice(1, -1)
        pts[inner] = (
            0.125 * np.roll(pts, 1, 0) + 0.75 * pts + 0.125 * np.roll(pts, -1, 0)
        )[inner]
    spline.points.foreach_set("co", np.c_[pts, np.ones(len(pts), dtype="f")].ravel())


def dynamic_trim(name, points, radius, mat, closed=False):
    """Build a narrow tube and update its mesh using the same path as the cloth."""
    n, sides = len(points), 10
    angle = np.arange(sides) * 2 * np.pi / sides
    ring = np.arange(n * sides).reshape(n, sides)
    nxt = np.roll(ring, -1, 1)
    faces = np.stack([ring, nxt, np.roll(nxt, -1, 0), np.roll(ring, -1, 0)], -1)
    if not closed:
        faces = faces[:-1]

    def geometry(raw):
        pts = np.array(raw, dtype=float)
        inner = slice(None) if closed else slice(1, -1)
        pts[inner] = (
            0.125 * np.roll(pts, 1, 0) + 0.75 * pts + 0.125 * np.roll(pts, -1, 0)
        )[inner]
        tangent = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
        if not closed:
            tangent[0], tangent[-1] = pts[1] - pts[0], pts[-1] - pts[-2]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.0e-10)
        normals = np.zeros_like(pts)
        # Transport a radial direction through bends without flipping the rings.
        radial = np.eye(3)[np.argmin(abs(tangent[0]))]
        for j, axis in enumerate(tangent):
            radial = radial - axis * np.dot(radial, axis)
            length = np.linalg.norm(radial)
            if length < 1.0e-6:
                radial = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
                length = max(np.linalg.norm(radial), 1.0e-10)
            normals[j] = radial = radial / length
        binormal = np.cross(tangent, normals)
        phi = angle[None, :]
        if closed:
            twist = np.arctan2(binormal[-1] @ normals[0], normals[-1] @ normals[0])
            phi = phi + np.linspace(0, twist, n)[:, None]
        offsets = (
            np.cos(phi)[..., None] * normals[:, None]
            + np.sin(phi)[..., None] * binormal[:, None]
        )
        return (pts[:, None] + radius * offsets).reshape(-1, 3)

    obj = mesh(name, geometry(points), faces.reshape(-1, 4), mat)
    return lambda xyz: update(obj, geometry(xyz))


def subjects(v, b, data):
    top, back = data["grid"]
    face_sets = []
    for side, g in enumerate((top, back)):
        f = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(
            -1, 4
        )
        face_sets.append(f[:, ::-1] if side else f)
    quads = np.vstack(face_sets)
    cloth = mesh("Sewn cover", v, quads, fabric("Dyed linen", "ffffff", "cover"))
    rest = data["rest"]
    uv = np.stack(
        [1 - rest[:, 0] / rest[:, 0].max(), 0.5 + rest[:, 2] / np.ptp(rest[:, 2])], -1
    )
    layer = cloth.data.uv_layers.new(name="Cut pattern")
    layer.data.foreach_set("uv", np.ascontiguousarray(uv[quads], dtype="f").ravel())
    sub = cloth.modifiers.new("Seam rounding", "SUBSURF")
    sub.levels = sub.render_levels = 1
    solid = cloth.modifiers.new("Fabric thickness", "SOLIDIFY")
    solid.thickness = 0.00085
    solid.offset = 0
    core = mesh(
        "Cotton insert",
        b,
        data["body_faces"],
        fabric("Cotton percale", "fffaea", "insert"),
    )
    attr = core.data.attributes.new("CottonUV", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", b.ravel())
    thread = fabric(
        "Welt", dict(sleeve="34544d", cushion="75371e", bolster="192e46")[CASE]
    )
    accent = fabric(
        "Binding", dict(sleeve="d2b27f", cushion="67301c", bolster="cfa367")[CASE]
    )
    edge = np.r_[top[::-1, 0], top[0, 1:-1], top[:, -1]]
    rim = data["rim"]
    welt = dynamic_trim("Side piping", v[edge], 0.00155, thread)
    hem = dynamic_trim("Folded binding", v[rim], 0.00165, accent, True)
    # The collider meridians include both equatorial side seams.
    rings = np.arange(1, len(b) - 1).reshape(-1, 112)
    seam = np.r_[0, rings[:, 0], len(b) - 1, rings[::-1, 56]]
    piping = dynamic_trim(
        "Insert piping", b[seam], 0.00155, fabric("Unbleached piping", "d9cdb4"), True
    )

    def apply(points, fill):
        update(cloth, points)
        update(core, fill)
        welt(points[edge])
        hem(points[rim])
        piping(fill[seam])
        bpy.context.view_layer.update()

    return apply


def box(name, center, size, radius, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if radius:
        bevel = obj.modifiers.new("Soft edge", "BEVEL")
        bevel.width, bevel.segments = radius, 6
        bevel.harden_normals = True
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    obj.data.materials.append(mat)
    return obj


def set_dressing():
    oak = fabric("Oiled oak", "ac7852", "oak", 0.48)
    sheet = fabric("Flax", "dac8ac", "linen")
    coverlet = fabric("Stonewash", "ac9780" if CASE != "cushion" else "8d9a8c", "linen")
    plaster = fabric("Limewash", "d8c5aa", "linen")
    box("Bedroom", (0, 1.02, 0.62), (9.0, 0.1, 4.0), 0.0, plaster)
    box("Floor", (0, 0, -0.47), (10.0, 8.0, 0.08), 0.0, oak)
    box("Frame", (0, 0, -0.215), (2.68, 1.64, 0.14), 0.025, oak)
    box("Headboard", (0, 0.82, 0.22), (2.67, 0.07, 0.93), 0.018, oak)
    box("Mattress", (0, 0, -0.08), (2.6, 1.56, 0.16), 0.065, sheet)
    # Shallow folds in a fitted sheet, kept below the collision plane.
    x, y = np.meshgrid(np.linspace(-1.23, 1.23, 320), np.linspace(-0.708, 0.708, 220))
    z = -0.0016 + 0.00042 * np.cos(36 * y + 8 * x + np.sin(20 * x)) * np.sin(
        13 * x + 29 * y
    )
    for j in range(11):
        band = y - 0.068 * j + 0.33 + 0.21 * x + 0.013 * np.cos(12 * x + j)
        z -= (
            (0.001 + 0.0014 * np.cos(3 * x + j) ** 2)
            * np.exp(-((band / 0.012) ** 2))
            * np.cos(6 * x + 3 * j) ** 8
        )
    # The mattress supports the sheet beneath its shallow valleys.
    bpy.data.objects["Mattress"].location.z -= 0.007
    g = np.arange(x.size).reshape(x.shape)
    quads = np.stack((g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]), -1)
    mesh(
        "Fitted linen",
        np.stack((x, y, z), -1).reshape(-1, 3),
        quads.reshape(-1, 4),
        sheet,
    )
    for i in range(3):
        obj = box(
            "Folded throw",
            (-0.34, 0.611 + i * 0.004, 0.021 + i * 0.043),
            (1.34 - i * 0.013, 0.337, 0.047),
            0.022,
            coverlet,
        )
        obj.rotation_euler.z = (i - 2) * 0.011
    yarn = fabric("Whip stitch", "d8cbb2", "linen")
    for i in range(68):
        y0 = 0.474 + i * 0.004
        cord(
            "Rib",
            [
                (-1.0, y0, 0.131),
                (0.28, y0, 0.131),
                (0.31, y0, 0.127),
                (0.317, y0, 0.109),
            ],
            0.0012,
            yarn if i in (4, 6, 7, 11) else coverlet,
        )
    for i in range(4):
        box(
            "Oak slat",
            (0.86, 0.408 + i * 0.093, 0.013),
            (0.66, 0.089, 0.037),
            0.006,
            oak,
        )
    pottery = fabric("Speckled clay", "b59170", "linen", 0.56)
    profile = [
        (0, 0.033),
        (0.056, 0.033),
        (0.068, 0.045),
        (0.081, 0.079),
        (0.084, 0.113),
        (0.077, 0.157),
        (0.048, 0.19),
        (0.031, 0.196),
        (0.031, 0.221),
        (0.026, 0.221),
        (0.026, 0.199),
        (0.019, 0.164),
        (0, 0.16),
    ]
    pts = np.array(
        [
            (0.665 + r * np.cos(t), 0.532 + r * np.sin(t), z)
            for r, z in profile
            for t in np.arange(64) * np.pi / 32
        ]
    )
    faces = np.array(
        [
            [
                i * 64 + j,
                i * 64 + (j + 1) % 64,
                (i + 1) * 64 + (j + 1) % 64,
                (i + 1) * 64 + j,
            ]
            for i in range(len(profile) - 1)
            for j in range(64)
        ]
    )
    vase = mesh("Earthenware", pts, faces, pottery)
    vase.modifiers.new("Wheel", "SUBSURF").render_levels = 2
    leaf = fabric("Olive leaves", "65704c", "plain", 0.55)
    bark = fabric("Stem", "785330")
    for i, (dx, dy, dz) in enumerate(
        [(-0.29, -0.07, 0.19), (-0.23, 0.03, 0.28), (0.105, -0.12, 0.26)]
    ):
        t = np.linspace(0, 1, 19)
        stem = np.stack(
            [
                0.665 + dx * t**1.45,
                0.532 + dy * t,
                0.184 + dz * t + 0.04 * np.sin(3 * t),
            ],
            -1,
        )
        cord("Twig", stem, 0.0016, bark)
        for j in range(5, 19):
            a = i * 1.6 + 2.65 * j
            d = np.array(
                [0.06 * np.cos(a), 0.06 * np.sin(a), 0.021 + 0.017 * np.sin(j)]
            )
            n = np.array([-0.012 * np.sin(a), 0.012 * np.cos(a), 0.008 * np.cos(j)])
            root = stem[j]
            m = root + d * 0.53
            pts = np.array([root, m - n, m + [0, 0, 0.004], m + n, root + d])
            lf = mesh(
                "Leaf",
                pts,
                np.array([[0, 1, 2], [0, 2, 3], [2, 1, 4], [3, 2, 4]]),
                leaf,
            )
            lf.modifiers.new("Taper", "SUBSURF").render_levels = 2


def lighting():
    def softbox(loc, energy, size, rgb):
        bpy.ops.object.light_add(type="AREA", location=loc)
        obj = bpy.context.object
        obj.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        obj.data.energy = energy
        obj.data.size = size
        obj.data.color = rgb

    softbox((-1.25, 0.22, 1.45), 43, 1.6, (1.0, 0.875, 0.71))
    softbox((1.45, -1.0, 1.42), 22, 1.9, (0.85, 0.92, 1.0))
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.rotation_euler = Vector((1.0, -0.34, -0.88)).to_track_quat("-Z", "Y").to_euler()
    sun.data.energy = 3.8
    sun.data.color = (1.0, 0.853, 0.69)
    sun.data.angle = 0.087
    # Physical window crossbars outside the camera frustum.
    trim = fabric("Window frame", "e5d2ba")
    for y in (-0.22, 0.025, 0.89):
        window = box("Window", (-1.37, y, 1.35), (0.085, 0.11, 3.0), 0.0, trim)
        window.visible_camera = False
    box(
        "Transom", (-1.37, 0.45, 1.77), (0.085, 3.0, 0.10), 0.0, trim
    ).visible_camera = False


def camera(cloth, body):
    bpy.ops.object.camera_add()
    cam = SC.camera = bpy.context.object
    direction = Vector(
        dict(
            sleeve=(0.65, -1.35, 1.39),
            cushion=(0.87, -1.12, 1.72),
            bolster=(1.0, -1.37, 1.15),
        )[CASE]
    ).normalized()
    quat = (-direction).to_track_quat("-Z", "Y")
    cam.rotation_euler = quat.to_euler()
    cam.data.lens = 58
    cam.data.sensor_width = 36
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = 6.3
    basis = np.array(quat.to_matrix())
    # Smooth the framing over the entire take, independent of render shards and STILLS.
    fits = []
    for v, b in zip(cloth, body):
        xyz = world(np.vstack([v, b])) @ basis
        center = (xyz.min(0) + xyz.max(0)) * 0.5
        d = (
            np.abs(xyz[:, :2] - center[:2]).max(1) * 2.34 * 58 / 36
            + xyz[:, 2]
            - center[2]
        ).max()
        fits.append([*center, d])
    fits = np.array(fits)
    t = np.arange(len(fits))
    weights = np.exp(-0.5 * ((t[:, None] - t) / 11.0) ** 2)
    w = weights / weights.sum(axis=1, keepdims=True)
    smooth = w @ fits
    # Preserve margins where a corner moves faster than the framing filter.
    required = (
        fits[:, 3]
        + np.abs(fits[:, :2] - smooth[:, :2]).max(1) * 2 * 58 / 36
        + fits[:, 2]
        - smooth[:, 2]
    )
    extra = np.maximum(0.0, required - smooth[:, 3])
    smooth[:, 3] += np.max(weights * extra, axis=1)

    def pose(i):
        cx, cy, cz, dist = smooth[i]
        cam.location = basis @ np.array([cx, cy, cz + dist])
        cam.data.dof.focus_distance = dist

    return pose


def draw(data, out, ids):
    cloth, body = data["positions"], data["body_positions"]
    if str(data["case"]) != CASE:
        raise ValueError("CASE differs from states.npz")
    if not ids or min(ids) < 0 or max(ids) >= len(cloth):
        raise ValueError(f"Invalid frame selection for {len(cloth)} samples")
    out.mkdir(parents=True, exist_ok=True)
    set_dressing()
    lighting()
    move = subjects(world(cloth[0]), world(body[0]), data)
    frame_camera = camera(cloth, body)
    for i in ids:
        SC.frame_set(i + 1)
        move(world(cloth[i]), world(body[i]))
        frame_camera(i)
        SC.render.filepath = str(out / f"{i:04d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    CASE, path, start, end, size, samples = sys.argv[sys.argv.index("--") + 1 :]
    if CASE not in PATTERNS:
        raise ValueError(CASE)
    out = Path(path).resolve()
    preview = os.getenv("PILLOW_ASSET_PREVIEW") == "1"
    settings(int(size), int(samples), preview or os.getenv("PILLOW_CPU") == "1")
    if preview:
        # Only the unrelaxed sewing pattern. Never write preview files into a take's frames.
        asset = Asset(CASE)
        draw(
            dict(
                case=CASE,
                grid=asset.grid,
                rest=asset.rest,
                rim=asset.rim,
                positions=asset.initial[None],
                body_positions=asset.body(0)[None, :-8],
                body_faces=asset.body_faces[:-12],
            ),
            out / "asset_preview" / CASE,
            [0],
        )
    else:
        selected = os.getenv("STILLS", "").strip()
        indices = range(int(start), int(end))
        if selected:
            wanted = set(map(int, selected.split(",")))
            indices = [i for i in indices if i in wanted]
        if indices:
            with np.load(out / "states.npz", allow_pickle=False) as states:
                draw(states, out / "frames", indices)

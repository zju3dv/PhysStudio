"""Cycles props and cotton/denim surface design in Blender world coordinates."""

from math import sin, cos, pi
import bpy
import numpy as np
from mathutils import Vector

SC = bpy.context.scene


def shader(name, color, rough=0.55, metallic=0.0, sheen=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Sheen Weight"].default_value = sheen
    return m


def node(m, kind, **params):
    n = m.node_tree.nodes.new("ShaderNode" + kind)
    for name, value in params.items():
        n.inputs[name].default_value = value
    return n


def link(m, a, output, b, input):
    m.node_tree.links.new(a.outputs[output], b.inputs[input])


def textured(name, lo, hi, scales, rough=0.5, sheen=0.0):
    m = shader(name, lo, rough, sheen=sheen)
    b = m.node_tree.nodes.get("Principled BSDF")
    coord = node(m, "TexCoord")
    vec = node(m, "VectorMath")
    vec.operation = "MULTIPLY"
    vec.inputs[1].default_value = scales
    link(m, coord, "Object", vec, 0)
    n = node(m, "TexNoise", Scale=1.0, Detail=5.0, Roughness=0.64, Distortion=0.32)
    link(m, vec, 0, n, 0)
    ramp = node(m, "ValToRGB")
    for e, col, u in zip(ramp.color_ramp.elements, [lo, hi], [0.22, 0.79]):
        e.position = u
        e.color = (*col, 1.0)
    link(m, n, "Fac", ramp, "Fac")
    link(m, ramp, 0, b, "Base Color")
    bump = node(m, "Bump", Strength=0.22, Distance=0.00045)
    link(m, n, "Fac", bump, "Height")
    link(m, bump, 0, b, "Normal")
    return m


def textile(case):
    """Pattern-space knit, folded bands, topstitch and pockets. Alpha stores relief."""
    pants = case == "trousers"
    w, h = (1024, 2304) if pants else (1792, 1512)
    i, j = np.meshgrid(
        np.linspace(-17 if pants else -32, 17 if pants else 32, w, dtype="f"),
        np.linspace(0, 82 if pants else 54, h, dtype="f"),
    )
    k = abs(i)
    colors = {
        "fold": (0.014, 0.061, 0.104),
        "hanger": (0.43, 0.083, 0.033),
        "trousers": (0.012, 0.036, 0.092),
    }
    base = np.array(colors[case], dtype="f")
    pix = np.ones((h, w, 4), "f")
    pix[:, :, :3] = base
    rgb = pix[:, :, :3]
    height = pix[:, :, 3]
    height[:] = 0.42

    def seam(d, along):
        rgb[abs(d) < 0.17] *= 0.74
        height[abs(d) < 0.17] -= 0.15
        thread = (abs(d) < 0.056) & ((along * 3.5) % 1 < 0.71)
        rgb[thread] = (0.41, 0.189, 0.054) if pants else base * 1.79 + 0.035
        height[thread] = 0.83

    if pants:
        # Pattern units are 12.5 mm. Bake everything in the garment's cut space.
        rnd = np.random.default_rng(3701)

        def field(nx, ny):
            # Smooth anisotropic dye variation and irregular yarn slubs.
            v = rnd.standard_normal((ny + 1, nx + 1), dtype=np.float32)

            def axis(n, count):
                t = np.arange(n, dtype="f") * (count / n)
                a = t.astype(np.int32)
                t -= a
                return a, t * t * (3 - 2 * t)

            x, u = axis(w, nx)
            y, vv = axis(h, ny)
            r = v[:, x] * (1 - u) + v[:, x + 1] * u
            return r[y] * (1 - vv[:, None]) + r[y + 1] * vv[:, None]

        def bell(t):
            return np.exp(-t * t)

        def tint(f):
            rgb[:] *= f[..., None]

        cloud = field(7, 16)
        warp = field(210, 23)
        stone = field(36, 83)
        wash = bell((k - 8.8 + 0.48 * cloud) / 5.7) * (
            0.54 * bell((j - 46) / 16)
            + 0.29 * bell((j - 19) / 8)
            + 0.23 * bell((j - 66) / 7)
        )
        dye = np.clip(
            0.97
            + 0.085 * cloud
            + 0.075 * stone
            + 0.105 * warp
            + 0.047 * field(19, 550),
            0.64,
            1.36,
        )
        rgb[:] = np.array([0.009, 0.029, 0.077], "f") + wash[..., None] * np.array(
            [0.035, 0.067, 0.100], "f"
        )
        tint(dye)
        height += 0.044 * warp + 0.025 * stone

        # Faded abrasion either side of the lap seam, muted flax thread.
        def welt(d, along, scale=1.0):
            ridge = bell(d / 0.27)
            groove = bell((d + 0.18) / 0.088)
            tint(1 + scale * (ridge * (0.38 + 0.09 * stone) - 0.47 * groove))
            height[:] += scale * (0.19 * ridge - 0.14 * groove)
            stitch = (abs(d) < 0.037) & ((along * 3.1) % 1 < 0.69)
            rgb[stitch] = np.array([0.236, 0.119, 0.044], "f") * dye[stitch, None]
            height[stitch] = 0.79

        def double(d, along):
            welt(d, along)
            welt(d + 0.29, along + 0.07, 0.72)

        double(k - 16.57, j)
        welt(np.where(j < 54, 1.42 - k, 8), j, 0.72)
        welt(np.where((j >= 54) & (j < 78.5), k - 0.19, 8), j)
        # Back yoke, cuff turn and waistband with a raised, worn edge.
        double(j - (76.0 + 0.148 * k), i)
        tint(
            1
            - 0.28 * (j < 1.38)
            - 0.27 * (j > 78.72)
            + 0.42 * bell((j - 0.19) / 0.17)
            + 0.48 * bell((j - 81.82) / 0.14)
            + 0.25 * bell((j - 78.8) / 0.28)
        )
        height[(j > 78.72) | (j < 1.38)] += 0.13
        for y in (1.18, 1.48, 78.99, 81.61):
            welt(j - y, i)
        # Tapered patch panels with indigo interiors, softened corners and a folded lip.
        x = k - 8.94
        y = j - 0.092 * x
        side = abs(x) - 5.03 + 0.051 * (74.7 - y)
        bottom = 63.9 + 0.43 * abs(x) - y
        d = np.maximum(np.maximum(side, bottom), y - 74.7)
        mask = d < 0
        tint(1 - 0.42 * bell((d - 0.09) / 0.16) + 0.26 * bell((d + 0.19) / 0.17))
        rgb[mask] = (
            np.array([0.006, 0.019, 0.053], "f")
            + (bell(x / 4.4) * bell((y - 69.1) / 4.5))[mask, None]
            * np.array([0.015, 0.031, 0.056], "f")
        ) * dye[mask, None]
        height[mask] += 0.135
        height -= 0.18 * bell((d - 0.06) / 0.095)
        double(d + 0.21, np.where(side >= np.maximum(bottom, y - 74.7), y, x))
        lip = (y > 73.46) & mask
        rgb[lip] *= 1.44
        height[lip] += 0.14
        welt(np.where(mask, y - 73.64, 8), x, 0.86)
        tint(1 - 0.31 * bell((y - 74.87) / 0.15) * bell((x / 5.2) ** 4))
        # Three denim belt carriers over the waistband, with bar tacks.
        edge = np.minimum(k, abs(k - 11.86)) - 0.57
        loop = np.maximum(edge, abs(j - 79.65) - 1.98)
        tint(1 - 0.55 * bell((loop - 0.07) / 0.15))
        inside = loop < 0
        rgb[inside] = np.array([0.019, 0.051, 0.112], "f") * dye[inside, None]
        height[inside] = 0.78
        welt(np.where(inside, edge + 0.13, 8), j, 0.62)
        tack = inside & (abs(abs(j - 79.65) - 1.73) < 0.087)
        rgb[tack] = (0.185, 0.093, 0.041)
        height[tack] = 0.88
    else:
        # Contrasting yarn stripes or a tonal pocket with a narrow welt.
        if case == "fold":
            band = j % 4.25
            rgb[(band < 0.63) & (j > 2) & (j < 50)] = (0.79, 0.689, 0.476)
            rgb[(band > 1.0) & (band < 1.18) & (j > 2) & (j < 50)] = (0.63, 0.484, 0.30)
        else:
            d = np.maximum(
                np.maximum(abs(i - 9) - 4.5, j - 42.3), 32 + 0.33 * abs(i - 9) - j
            )
            rgb[d < 0] *= 0.83
            height[d < 0] += 0.11
            seam(d, i + j)
            seam(np.where(abs(i - 9) < 4.5, j - 41.25, 2), i)
        neck = np.hypot(np.maximum(k - 7, 0), 54 - j)
        cuff = 32 - k
        bands = (neck < 1.42) | (cuff < 1.64) | (j < 1.62)
        rgb[bands] = base * 0.63
        height[bands] += 0.16
        height[bands] += 0.11 * np.cos((i + j)[bands] * pi * 13)
        seam(neck - 1.45, i)
        for d in (0.94, 1.23):
            seam(j - d, i)
            seam(cuff - d, j)
    rng = np.random.default_rng(43)
    fibers = rng.standard_normal((h, w), dtype=np.float32)
    twill = (
        np.sin((i + j * 0.68) * pi * 13.2) if pants else np.cos(i * 35) * np.sin(j * 34)
    )
    height += 0.12 * twill + 0.081 * fibers
    rgb *= np.clip(1 + fibers * 0.084 + twill * 0.12, 0.4, 1.7)[:, :, None]
    im = bpy.data.images.new(
        "Selvedge", width=w, height=h, alpha=True, float_buffer=True
    )
    im.colorspace_settings.name = "Non-Color"
    im.alpha_mode = "CHANNEL_PACKED"
    im.pixels.foreach_set(pix.ravel())
    im.update()
    m = shader("Brushed twill" if pants else "Combed cotton", base, 0.81, sheen=0.104)
    b = m.node_tree.nodes.get("Principled BSDF")
    tex = node(m, "TexImage")
    tex.image = im
    tex.extension = "EXTEND"
    grain = node(m, "TexNoise", Scale=198.0, Detail=3.0, Roughness=0.6)
    uv = node(m, "TexCoord")
    link(m, uv, "UV", grain, "Vector")
    tint = node(m, "ValToRGB")
    for e, c, u in zip(tint.color_ramp.elements, [0.52, 1.32], [0.26, 0.74]):
        e.position = u
        e.color = (c, c, c, 1.0)
    link(m, grain, "Fac", tint, "Fac")
    mod = node(m, "MixRGB")
    mod.blend_type = "MULTIPLY"
    mod.inputs[0].default_value = 0.62
    link(m, tex, "Color", mod, 1)
    link(m, tint, 0, mod, 2)
    link(m, mod, 0, b, "Base Color")
    bump = node(m, "Bump", Strength=0.55, Distance=0.00063)
    link(m, tex, "Alpha", bump, "Height")
    link(m, bump, 0, b, "Normal")
    return m


def finish(o, m, bevel=0, smooth=False):
    o.data.materials.append(m)
    if smooth:
        for f in o.data.polygons:
            f.use_smooth = True
    if bevel:
        b = o.modifiers.new("Eased edges", "BEVEL")
        b.width = bevel
        b.segments = 5
        b.harden_normals = True
        o.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return o


def box(loc, size, m, r=0.002):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    for v in o.data.vertices:
        v.co = Vector([v.co[i] * size[i] for i in range(3)])
    return finish(o, m, r)


def rod(a, b, r, m, bevel=0.001):
    vec = Vector(b) - Vector(a)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=64, radius=r, depth=vec.length, location=(Vector(a) + Vector(b)) * 0.5
    )
    o = bpy.context.object
    o.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
    return finish(o, m, bevel, True)


def cord(points, r, m):
    data = bpy.data.curves.new("Bent rod", "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = r
    data.bevel_resolution = 4
    data.use_fill_caps = True
    s = data.splines.new("POLY")
    s.points.add(len(points) - 1)
    for p, xyz in zip(s.points, points):
        p.co = (*xyz, 1)
    o = bpy.data.objects.new("Rod", data)
    SC.collection.objects.link(o)
    data.materials.append(m)
    return o


def mesh(v, f, m):
    d = bpy.data.meshes.new("Surface")
    d.from_pydata(v.tolist(), [], f.tolist())
    d.update()
    o = bpy.data.objects.new(m.name, d)
    SC.collection.objects.link(o)
    return finish(o, m, smooth=True)


def aim(o, focus):
    o.rotation_euler = (Vector(focus) - o.location).to_track_quat("-Z", "Y").to_euler()


def light(loc, focus, power, size, color):
    bpy.ops.object.light_add(type="AREA", location=loc)
    o = bpy.context.object
    aim(o, focus)
    o.data.energy = power
    o.data.color = color
    o.data.shape = "DISK"
    o.data.size = size
    return o


def camera(loc, focus, width):
    bpy.ops.object.camera_add(location=loc)
    o = SC.camera = bpy.context.object
    aim(o, focus)
    o.data.lens = 36 * (Vector(loc) - Vector(focus)).length / width
    o.data.dof.use_dof = True
    o.data.dof.focus_distance = (Vector(loc) - Vector(focus)).length
    o.data.dof.aperture_fstop = 7.1
    return o


def still_life(wood, brass, ivory, linen, pecan):
    for i in range(-5, 6):
        box((0, i * 0.147, -0.0325), (1.58, 0.14665, 0.065), wood, 0.0007)
    # Thread bobbins and a turned tray beside the shirt.
    x, y = 0.394, 0.435
    rod((x, y, 0.002), (x, y, 0.014), 0.098, pecan, 0.005)
    cord(
        [
            (x + 0.094 * cos(t), y + 0.094 * sin(t), 0.015)
            for t in np.linspace(0, 2 * pi, 90)
        ],
        0.005,
        pecan,
    )
    for dx, dy, h, mat in [
        (-0.036, -0.02, 0.078, ivory),
        (0.027, 0.023, 0.096, linen),
        (0.033, -0.042, 0.055, ivory),
    ]:
        a, b = x + dx, y + dy
        rod((a, b, 0.014), (a, b, h), 0.021, mat, 0.004)
        for z in (0.017, h):
            rod((a, b, z - 0.003), (a, b, z + 0.003), 0.026, wood, 0.0014)
        rod((a, b, h + 0.002), (a, b, h + 0.0035), 0.006, pecan)
        for z in np.arange(0.026, h - 0.008, 0.003):
            rod((a, b, z), (a, b, z + 0.001), 0.0213, mat, 0.0003)
    for i, m in enumerate((linen, ivory)):
        o = box((-0.463, 0.442, 0.022 + i * 0.043), (0.255, 0.185, 0.045), m, 0.018)
        o.rotation_euler.z = -0.18 + i * 0.074
    # Brass dressmaker's shears, resting closed along the right edge.
    blade = shader("Brushed steel", (0.44, 0.46, 0.49), 0.29, 0.86)
    for sign in (-1, 1):
        x = 0.448 + sign * 0.026
        cord(
            [
                (x + 0.022 * cos(t), -0.322 + 0.034 * sin(t), 0.006)
                for t in np.linspace(0, 2 * pi, 64)
            ],
            0.0044,
            brass,
        )
        cord([(x, -0.29, 0.006), (0.444, -0.256, 0.006)], 0.0044, brass)
        o = box(
            (0.444 + sign * 0.004, -0.204, 0.006), (0.009, 0.115, 0.004), blade, 0.001
        )
        o.rotation_euler.z = sign * 0.045
    rod((0.444, -0.256, 0.003), (0.444, -0.256, 0.011), 0.008, brass)


def interior(case):
    wood = textured(
        "White oak", (0.29, 0.137, 0.052), (0.65, 0.421, 0.214), (2.2, 78, 90)
    )
    pecan = textured(
        "Walnut", (0.067, 0.024, 0.011), (0.279, 0.105, 0.033), (3, 55, 54)
    )
    brass = shader("Aged brass", (0.58, 0.32, 0.106), 0.29, 0.82)
    ivory = textured(
        "Oatmeal", (0.46, 0.355, 0.225), (0.86, 0.76, 0.57), (340, 340, 360), 0.86, 0.2
    )
    linen = textured(
        "Sage linen",
        (0.064, 0.106, 0.084),
        (0.241, 0.305, 0.219),
        (400, 400, 400),
        0.81,
        0.26,
    )
    plaster = textured(
        "Limewash", (0.478, 0.397, 0.30), (0.716, 0.641, 0.503), (4.0, 4.0, 4.0), 0.92
    )
    if case == "fold":
        still_life(wood, brass, ivory, linen, pecan)
        box((0, 0, -0.69), (7, 7, 0.08), plaster)
        light((-1.22, 0.63, 1.75), (0, 0, 0), 106, 0.84, (1, 0.867, 0.685))
        light((0.7, -0.62, 1.18), (0, 0, 0), 25, 1.4, (0.79, 0.89, 1))
    else:
        # Recessed oak shelving against a limewashed wall.
        box((0, 0.84, 0.7), (8, 0.09, 4), plaster)
        box((0, 0, -0.315), (7, 7, 0.08), wood)
        box((0, 0.51, -0.161), (3, 0.5, 0.071), wood, 0.009)
        for x in (-0.63, -1.18):
            box((x, 0.55, 0.55), (0.039, 0.482, 1.53), wood, 0.004)
        for z in [0.134, 0.517, 0.928, 1.28]:
            box((-0.91, 0.55, z), (0.51, 0.474, 0.033), wood, 0.003)
        for level in [0.15, 0.533]:
            for a, mat in enumerate([linen, ivory, ivory, linen]):
                box(
                    (-0.916 + 0.009 * sin(a), 0.544, level + 0.03 + 0.058 * a),
                    (0.391, 0.343, 0.062),
                    mat,
                    0.024,
                )
        # Vertical walnut slats, woven cushions and a turned ceramic vase.
        for k in range(22):
            box((0.50 + 0.039 * k, 0.743, 0.583), (0.032, 0.058, 1.59), wood, 0.003)
        for k, mat in enumerate([ivory, linen]):
            box((0.62, 0.502, -0.083 + 0.077 * k), (0.393, 0.355, 0.082), mat, 0.032)
        pot = shader("Stoneware", (0.52, 0.305, 0.164), 0.41)
        rod((0.65, 0.497, 0.036), (0.65, 0.497, 0.24), 0.104, pot, 0.026)
        leaf = shader("Olive", (0.064, 0.117, 0.042), 0.48)
        for j in range(4):
            a = 1.2 + j * 1.5
            origin = Vector((0.65, 0.497, 0.227))
            direction = Vector((0.119 * cos(a), 0.135 * sin(a), 0.314 + 0.08 * sin(a)))
            cord([origin, origin + direction], 0.002, leaf)
            for k in range(3, 10):
                axis = Vector(
                    (0.067 * cos(k * 2.3 + a), 0.061 * sin(k * 2.3 + a), 0.046)
                )
                p = origin + direction * k / 10
                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=16, ring_count=8, location=p + axis / 2
                )
                o = bpy.context.object
                o.scale = (0.018, 0.003, 0.048)
                o.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
                finish(o, leaf, smooth=True)
        light((-1.74, -0.84, 1.89), (0, 0, 0.49), 135, 1.08, (1, 0.84, 0.672))
        light((1.36, -1.16, 1.1), (0, 0, 0.46), 36, 1.65, (0.814, 0.882, 1))
        light((0.064, 0.575, 1.637), (0, 0, 0.43), 47, 0.748, (1, 0.831, 0.64))
    # Window mullions cast shadows outside the set.
    if case == "fold":
        light((-2.2, -0.94, 2.47), (0, 0, 0), 217, 0.27, (1.0, 0.86, 0.66))
        for q in (-0.37, 0.38):
            box(
                (-1.1 + q, -0.47, 1.235), (0.047, 2.7, 0.028), pecan
            ).visible_camera = False
        box((-1.1, -0.86, 1.235), (2.1, 0.048, 0.028), pecan).visible_camera = False
    else:
        light((-2.58, -2.07, 2.49), (0, 0, 0.48), 338, 0.28, (1.0, 0.859, 0.65))
        for z in (1.075, 1.785):
            box((-1.29, -1.01, z), (0.046, 3.8, 0.056), pecan).visible_camera = False
        for y in (-1.45, -0.66):
            box((-1.29, y, 1.2), (0.048, 0.054, 2.5), pecan).visible_camera = False
    return wood, brass, pecan


def fittings(case, wood, brass, pecan):
    """Moving hanger hardware. The rendered rail itself comes from recorded vertices."""
    items = []
    if case == "trousers":
        for side in (-1, 1):
            items.append(
                rod((side * 0.271, 0, 0.679), (side * 0.271, 0, 0.843), 0.0075, brass)
            )
            items.append(
                rod((side * 0.271, 0, 0.658), (side * 0.271, 0, 0.706), 0.011, brass)
            )
        items.append(box((0, 0, 0.842), (0.572, 0.037, 0.032), pecan, 0.011))
        base = 0.855
    else:
        base = 0.632
    items.append(rod((0, 0, base), (0, 0, base + 0.031), 0.0095, brass, 0.0018))
    items.append(rod((0, 0, base + 0.027), (0, 0, base + 0.111), 0.0046, brass))
    points = [(0, 0, base + 0.11), (0.002, 0, base + 0.121), (0.012, 0, base + 0.132)]
    points.extend(
        [
            (0.038 * cos(t), 0, base + 0.169 + 0.038 * sin(t))
            for t in np.linspace(-1.23, pi + 0.31, 70)
        ]
    )
    items.append(cord(points, 0.0046, brass))
    # A small wooden lifting dowel suspended from above, seated inside the hook.
    items.append(
        rod((0, -0.067, base + 0.184), (0, 0.067, base + 0.184), 0.018, pecan, 0.0025)
    )
    for side in (-1, 1):
        items.append(
            rod(
                (0, side * 0.05, base + 0.184),
                (0, side * 0.05, base + 1.16),
                0.0025,
                brass,
            )
        )
    return [(o, o.location.copy()) for o in items]

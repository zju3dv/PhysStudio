"""Geometry, food shaders and physically based camera helpers for Blender 4.2.

World coordinates retain the solver convention. Y is up and the orthogonal
image plane basis is set directly on the camera.
"""
from pathlib import Path
from math import sin, cos, pi, radians

import bpy
from mathutils import Vector, Matrix
import numpy as np

scene = bpy.context.scene
A = np.asarray
UP = np.array([0.0, 1.0, 0.0])


def unit(a):
    return A(a) / np.linalg.norm(a)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))


def mix(a, b, u):
    return a + (b - a) * u


def basis(az):
    a = radians(az)
    return np.array([cos(a), 0.0, -sin(a)]), np.array([sin(a), 0.0, cos(a)])


def rgba(value):
    if type(value) == str:
        s = value.strip("#")
        col = np.array([int(s[i : i + 2], 16) for i in [0, 2, 4]]) / 255.0
        col = np.where(col < 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4)
        return (*col, 1.0)
    if hasattr(value, "__len__"):
        return tuple(value[:3]) + (1.0,)
    return (value,) * 3 + (1.0,)


def create(name, data=None, where=(0, 0, 0)):
    o = bpy.data.objects.new(name, data)
    scene.collection.objects.link(o)
    o.location = where
    return o


def assign(o, mat):
    if mat is not None:
        if isinstance(mat, (tuple, list)):
            for m in mat:
                o.data.materials.append(m)
        else:
            o.data.materials.append(mat)
    return o


def socket(t, v):
    return isinstance(v, bpy.types.NodeSocket)


class Shader:
    def __init__(self, name, base="#dddddd", rough=0.4, metal=0.0, **kw):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.nodes = self.tree.nodes
        self.bs = self.nodes.get("Principled BSDF")
        self.out = self.nodes.get("Material Output")
        self._loc = -180
        self.surface(base, rough, metal, **kw)

    def set(self, dest, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, dest)
        else:
            if dest.type == "RGBA":
                value = rgba(value)
            dest.default_value = value

    def surf(self, key, value):
        self.set(self.bs.inputs[key], value)

    def surface(self, base=None, rough=None, metal=None, **kw):
        if base is not None:
            self.surf("Base Color", base)
        if rough is not None:
            self.surf("Roughness", rough)
        if metal is not None:
            self.surf("Metallic", metal)
        names = dict(
            coat="Coat Weight",
            cr="Coat Roughness",
            spec="Specular IOR Level",
            sss="Subsurface Weight",
            size="Subsurface Scale",
            rad="Subsurface Radius",
            sheen="Sheen Weight",
            trans="Transmission Weight",
            ior="IOR",
            emit="Emission Color",
            glow="Emission Strength",
            normal="Normal",
            anisotropy="Anisotropic",
        )
        for k, v in kw.items():
            self.surf(names.get(k, k), v)
        return self

    def node(self, kind):
        n = self.nodes.new("ShaderNode" + kind)
        n.location = (self._loc, 0)
        self._loc -= 215
        return n

    def tex(self, which="Object"):
        return self.node("TexCoord").outputs[which]

    def attr(self, key="Rest", channel="Vector"):
        n = self.node("Attribute")
        n.attribute_name = key
        return n.outputs[channel]

    def pos(self):
        return self.node("NewGeometry").outputs["Position"]

    def xyz(self, q):
        n = self.node("SeparateXYZ")
        self.set(n.inputs[0], q)
        return tuple(n.outputs)

    def join(self, x=0.0, y=0.0, z=0.0):
        n = self.node("CombineXYZ")
        for i, a in enumerate([x, y, z]):
            self.set(n.inputs[i], a)
        return n.outputs[0]

    def val(self, op, *args, clip=False):
        n = self.node("Math")
        n.operation = op
        n.use_clamp = clip
        for i, v in enumerate(args):
            self.set(n.inputs[i], v)
        return n.outputs[0]

    def add(self, a, b):
        return self.val("ADD", a, b)

    def mul(self, a, b):
        return self.val("MULTIPLY", a, b)

    def sub(self, a, b):
        return self.val("SUBTRACT", a, b)

    def mad(self, a, b, c, clip=False):
        return self.val("MULTIPLY_ADD", a, b, c, clip=clip)

    def map(self, f, a, b, clip=True):
        return self.mad(f, 1.0 / (b - a), -a / (b - a), clip)

    def mix(self, w, x, y, mode="MIX"):
        n = self.node("MixRGB")
        n.blend_type = mode
        self.set(n.inputs[0], w)
        self.set(n.inputs[1], x)
        self.set(n.inputs[2], y)
        return n.outputs[0]

    def vec(self, op, *args):
        n = self.node("VectorMath")
        n.operation = op
        for i, v in enumerate(args):
            self.set(n.inputs[3 if op == "SCALE" and i == 1 else i], v)
        return n.outputs[1 if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else 0]

    def scale(self, q, a):
        return (
            self.vec("MULTIPLY", q, a)
            if isinstance(a, (tuple, list, np.ndarray))
            else self.vec("SCALE", q, a)
        )

    def dot(self, q, v):
        return self.vec("DOT_PRODUCT", q, v)

    def plus(self, q, v):
        return self.vec("ADD", q, v)

    def noise(self, vec, scale=1.0, detail=3.0, rough=0.55, distortion=0.0, color=False):
        n = self.node("TexNoise")
        n.noise_dimensions = "3D"
        for k, v in [
            ("Vector", vec),
            ("Scale", scale),
            ("Detail", detail),
            ("Roughness", rough),
            ("Distortion", distortion),
        ]:
            self.set(n.inputs[k], v)
        return n.outputs[1 if color else 0]

    def vor(self, vec, scale=1.0, feature="F1", color=False):
        n = self.node("TexVoronoi")
        n.voronoi_dimensions = "3D"
        n.feature = feature
        self.set(n.inputs["Vector"], vec)
        self.set(n.inputs["Scale"], scale)
        return n.outputs["Color" if color else "Distance"]

    def warp(self, q, scale, strength, detail=3.0, rough=0.55):
        field = self.noise(q, scale, detail, rough, color=True)
        return self.plus(q, self.scale(self.vec("SUBTRACT", field, (0.5, 0.5, 0.5)), strength))

    def ramp(self, f, stops, mode="LINEAR"):
        n = self.node("ValToRGB")
        ramp = n.color_ramp
        ramp.interpolation = mode
        ramp.elements.remove(ramp.elements[1])
        for i, (p, c) in enumerate(stops):
            e = ramp.elements.new(p) if i else ramp.elements[0]
            e.position = p
            e.color = rgba(c)
        self.set(n.inputs[0], f)
        return n.outputs[0]

    def bump(self, height, dist, strength=1.0, previous=None, coat=False):
        n = self.node("Bump")
        self.set(n.inputs["Distance"], dist)
        self.set(n.inputs["Height"], height)
        self.set(n.inputs["Strength"], strength)
        if previous is not None:
            self.set(n.inputs["Normal"], previous)
        self.surf("Normal", n.outputs[0])
        if coat:
            self.surf("Coat Normal", n.outputs[0])
        return n.outputs[0]

    def arrange(self):
        def walk(node, depth):
            if depth <= levels.get(node, -1):
                return
            levels[node] = depth
            for sock in node.inputs:
                for l in sock.links:
                    walk(l.from_node, depth + 1)

        levels = {}
        walk(self.out, 0)
        row = {}
        for n, d in levels.items():
            offset = row.get(d, 0)
            n.location = (-d * 305, -offset)
            row[d] = offset + (740 if n == self.bs else 430)


def simple(name, base="#dddddd", rough=0.36, metal=0.0, **kw):
    return Shader(name, base, rough, metal, **kw).mat


def mesh(name, vertices, faces, material=None, smooth=True):
    m = bpy.data.meshes.new(name)
    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        t = np.ascontiguousarray(faces, dtype=np.int32)
        points = np.ascontiguousarray(vertices, dtype=np.float32)
        m.vertices.add(len(points))
        m.vertices.foreach_set("co", points.ravel())
        m.loops.add(t.size)
        m.loops.foreach_set("vertex_index", t.ravel())
        m.polygons.add(len(t))
        m.polygons.foreach_set("loop_start", np.arange(0, t.size, t.shape[1], dtype=np.int32))
        m.update(calc_edges=True)
    else:
        m.from_pydata(vertices, [], faces)
        m.update()
    if smooth:
        m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), np.bool_))
    return assign(create(name, m), material)


def attribute(o, name, values, dim=3):
    m = o.data
    at = m.attributes.new(name, "FLOAT_VECTOR" if dim == 3 else "FLOAT", "POINT")
    key = "vector" if dim == 3 else "value"
    at.data.foreach_set(key, np.ascontiguousarray(values, dtype=np.float32).ravel())


def food(src, mats, name):
    o = mesh(name, src["x"], src["tri"], mats)
    o.data.polygons.foreach_set("material_index", np.ascontiguousarray(src["mat"], np.int32))
    attribute(o, "Rest", src["X"])
    attribute(o, "Damage", src["d"], 1)
    o.data.update()
    return o


def bevel(o, r, steps=5, limit=True, weighted=True):
    if r > 0:
        m = o.modifiers.new("Rolled edge", "BEVEL")
        m.width = r
        m.segments = steps
        m.limit_method = "ANGLE" if limit else "NONE"
        m.angle_limit = 0.32
        m.harden_normals = True
        if weighted:
            m = o.modifiers.new("Face normals", "WEIGHTED_NORMAL")
            m.keep_sharp = True
    return o


def box(name, p, size, mat=None, rounding=0.0, steps=5, az=0.0):
    v = np.array(
        [
            (-1, -1, -1),
            (1, -1, -1),
            (1, 1, -1),
            (-1, 1, -1),
            (-1, -1, 1),
            (1, -1, 1),
            (1, 1, 1),
            (-1, 1, 1),
        ],
        float,
    ) * (0.5 * A(size))
    f = np.array(
        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]
    )
    o = mesh(name, v, f, mat, False)
    o.location = p
    o.rotation_euler[1] = radians(az)
    return bevel(o, rounding, steps)


def sphere(name, p, r, mat=None, segments=40, rings=24):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, location=p, radius=1.0
    )
    o = bpy.context.object
    o.name = name
    o.scale = (r,) * 3 if np.isscalar(r) else r
    o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), np.bool_))
    return assign(o, mat)


def rod(name, a, b, r, mat=None, r2=None, edge=0.0, segments=48):
    a, b = A(a), A(b)
    v = b - a
    bpy.ops.mesh.primitive_cone_add(
        vertices=segments,
        radius1=r,
        radius2=r if r2 is None else r2,
        depth=np.linalg.norm(v),
        location=(a + b) * 0.5,
    )
    o = bpy.context.object
    o.name = name
    o.rotation_euler = Vector(v).to_track_quat("Z", "Y").to_euler()
    for f in o.data.polygons:
        f.use_smooth = len(f.vertices) == 4
    return bevel(assign(o, mat), edge, 4)


def strip(n, m, cyclic=True, close=False, flip=False):
    i, j = np.indices((n if close else n - 1, m if cyclic else m - 1))
    l = (j + 1) % m
    k = (i + 1) % n
    f = np.stack([i * m + j, k * m + j, k * m + l, i * m + l], -1).reshape(-1, 4)
    return f[:, ::-1] if flip else f


def lathe(name, at, profile, mat, res=128, warp=None):
    # Profile runs from the underside around the rim towards the centre.
    r, h = A(profile).T
    phi = np.arange(res) * 2 * pi / res
    x = np.maximum(r[:, None], 1.0e-6) * np.cos(phi)
    z = np.maximum(r[:, None], 1.0e-6) * np.sin(phi)
    q = np.stack([x, np.broadcast_to(h[:, None], x.shape), z], axis=-1)
    if warp is not None:
        q = warp(q, phi)
    o = mesh(name, q.reshape(-1, 3), strip(len(h), res), mat)
    o.location = at
    return o


def path(name, coords, r, mat, sides=4, bezier=True, radii=None, cyclic=False):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.bevel_depth = r
    c.bevel_resolution = sides
    c.resolution_u = 12
    c.use_fill_caps = True
    spline = c.splines.new("BEZIER" if bezier else "POLY")
    spline.use_cyclic_u = cyclic
    pts = spline.bezier_points if bezier else spline.points
    pts.add(len(coords) - 1)
    for i, (p, u) in enumerate(zip(pts, coords)):
        if bezier:
            p.co = u
            p.handle_left_type = "AUTO"
            p.handle_right_type = "AUTO"
        else:
            p.co = (*u, 1.0)
        if radii is not None:
            p.radius = radii[i]
    return assign(create(name, c), mat)


def look(target, az, el, span, lens=55.0, aperture=2.8, focus=None):
    if not scene.camera:
        scene.camera = create("Lens", bpy.data.cameras.new("Lens"))
    cam = scene.camera
    right, to_view = basis(az)
    to_view = to_view * cos(radians(el)) + UP * sin(radians(el))
    up = np.cross(to_view, right)
    d = span * lens / 36.0
    target = A(target)
    origin = target + d * to_view
    M = Matrix((right, up, to_view)).transposed().to_4x4()
    M.translation = Vector(origin)
    cam.matrix_world = M
    c = cam.data
    c.lens = lens
    c.sensor_width = 36.0
    c.sensor_fit = "HORIZONTAL"
    c.dof.use_dof = aperture > 0
    c.dof.aperture_fstop = abs(aperture)
    c.dof.aperture_blades = 9
    c.dof.focus_distance = d if focus is None else np.dot(origin - A(focus), to_view)
    c.clip_start = 0.005
    c.clip_end = 50.0
    return cam


def light(name, at, target, watts, size, tint=(1.0, 1.0, 1.0), gloss=1.0, ellipse=False):
    m = bpy.data.lights.new(name, "AREA")
    m.energy = watts
    m.color = rgba(tint)[:3]
    if np.isscalar(size):
        m.shape = "DISK"
        m.size = size
    else:
        m.shape = "ELLIPSE" if ellipse else "RECTANGLE"
        m.size, m.size_y = size
    o = create(name, m, at)
    o.rotation_euler = Vector(A(target) - A(at)).to_track_quat("-Z", "Y").to_euler()
    o.visible_glossy = gloss > 0.0
    o.visible_transmission = gloss > 0.0
    return o


def world(name="studio", level=0.3, angle=0.0, flat=None):
    w = bpy.data.worlds.new("Ambient studio")
    scene.world = w
    w.use_nodes = True
    nodes = w.node_tree.nodes
    link = w.node_tree.links.new
    bg = nodes.get("Background")
    bg.inputs[1].default_value = level
    if flat is not None:
        bg.inputs[0].default_value = rgba(flat)
        return
    env = nodes.new("ShaderNodeTexEnvironment")
    path = Path(bpy.utils.resource_path("LOCAL")) / "datafiles/studiolights/world" / (name + ".exr")
    env.image = bpy.data.images.load(str(path), check_existing=True)
    tex = nodes.new("ShaderNodeTexCoord")
    m = nodes.new("ShaderNodeMapping")
    m.inputs["Rotation"].default_value = (pi / 2, 0.0, radians(angle))
    link(tex.outputs["Generated"], m.inputs[0])
    link(m.outputs[0], env.inputs["Vector"])
    link(env.outputs["Color"], bg.inputs[0])

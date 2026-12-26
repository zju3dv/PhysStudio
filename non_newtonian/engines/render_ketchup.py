"""Cycles product shot for the saved PhysStudio ketchup meshes (Blender 4.2).

blender -b -P render_ketchup.py -- ketchup OUT 0 144 1080 20
All model coordinates are in mm. A common parent converts to camera metres.
"""
from math import cos, sin, pi
from pathlib import Path
import os
import sys

import bpy
import numpy as np
from mathutils import Vector


kind, directory, first, stop, width, samples = sys.argv[sys.argv.index("--") + 1:]
if kind != "ketchup":
    raise ValueError("Expected ketchup")
out = Path(directory)
(out / "frames").mkdir(exist_ok=True, parents=True)
MM = 0.001
rng = np.random.default_rng(3047)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if not any(dev.use and dev.type == "OPTIX" for dev in prefs.devices):
    raise RuntimeError("Ketchup requires an OptiX GPU")
cy = scene.cycles
cy.device = "GPU"
cy.samples = int(samples)
cy.use_denoising = True
cy.denoiser = "OPTIX"
cy.max_bounces = 4
cy.diffuse_bounces = 2
cy.glossy_bounces = 2
cy.sample_clamp_indirect = 3.5
cy.caustics_reflective = False
cy.caustics_refractive = False
render = scene.render
render.use_persistent_data = True
render.resolution_x = render.resolution_y = int(width)
render.resolution_percentage = 100
render.fps = 24
render.image_settings.file_format = "PNG"
render.image_settings.color_mode = "RGB"
render.image_settings.compression = 18
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = bpy.data.worlds.new("Cool skylight")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (.74, .85, 1., 1.)
bg.inputs[1].default_value = .23


def place(name, data=None, parent=None, pos=(0, 0, 0)):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = pos
    return obj


root = place("Millimetres")
root.scale = (MM,) * 3


def mesh(name, points, faces, mat, parent=root, pos=(0, 0, 0)):
    data = bpy.data.meshes.new(name)
    data.from_pydata(np.asarray(points).reshape(-1, 3).tolist(), [], faces)
    data.materials.append(mat)
    data.update()
    data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), dtype=bool))
    return place(name, data, parent, pos)


def grid(rows, cols, wrap=False):
    a = np.arange((rows - 1) * cols).reshape(rows - 1, cols)
    b = np.roll(a, -1, axis=1)
    quads = np.stack([a, b, b + cols, a + cols], axis=2)
    return quads[:, :None if wrap else -1].reshape(-1, 4).tolist()


def lathe(name, profile, mat, parent=root, n=128, shape=None):
    # Follow the section from underside to outside to top. Weld axial poles.
    r, z = np.array(profile, dtype=float).T[:, :, None]
    angle = np.arange(n) * (2 * pi / n)
    radius = r if shape is None else shape(r, z, angle)
    points = np.stack(np.broadcast_arrays(radius * np.cos(angle),
                                          radius * np.sin(angle), z), axis=2)
    bottom, top = profile[0][0] == 0, profile[-1][0] == 0
    rings = points[int(bottom):len(points) - int(top)]
    faces = grid(len(rings), n, True)
    pts = rings.reshape(-1, 3).tolist()
    if bottom:
        faces.extend([[len(pts), (i + 1) % n, i] for i in range(n)])
        pts.append([0, 0, profile[0][1]])
    if top:
        j = (len(rings) - 1) * n
        faces.extend([[j + i, j + (i + 1) % n, len(pts)] for i in range(n)])
        pts.append([0, 0, profile[-1][1]])
    return mesh(name, pts, faces, mat, parent)


class Finish:
    """Shortcuts for a Principled shader with millimetre-scale surface relief."""
    def __init__(self, name, color, rough, coat=0., ior=1.46, sss=0., depth=.6):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.p = self.tree.nodes["Principled BSDF"]
        for key, value in {"Base Color": (*color, 1.), "Roughness": rough, "IOR": ior,
                           "Coat Weight": coat, "Coat Roughness": .16,
                           "Subsurface Weight": sss, "Subsurface Scale": depth * MM}.items():
            self.p.inputs[key].default_value = value
        self.xyz = self.node("ShaderNodeTexCoord").outputs["Object"]

    def node(self, kind, **kwargs):
        node = self.tree.nodes.new(kind)
        for k, v in kwargs.items():
            if isinstance(v, bpy.types.NodeSocket):
                self.tree.links.new(v, node.inputs[k])
            else:
                node.inputs[k].default_value = v
        return node

    def connect(self, socket, key):
        self.tree.links.new(socket, self.p.inputs[key])

    def vector(self, op, a, b):
        node = self.node("ShaderNodeVectorMath")
        node.operation = op
        self.tree.links.new(a, node.inputs[0])
        if isinstance(b, bpy.types.NodeSocket):
            self.tree.links.new(b, node.inputs[1])
        else:
            node.inputs[1].default_value = b
        return node.outputs[0]

    def noise(self, scale, detail=3., distortion=0., coord=None):
        return self.node("ShaderNodeTexNoise", Vector=self.xyz if coord is None else coord,
                         Scale=scale, Detail=detail, Roughness=.63,
                         Distortion=distortion).outputs["Fac"]

    def ramp(self, signal, stops):
        node = self.node("ShaderNodeValToRGB", Fac=signal)
        elements = node.color_ramp.elements
        elements.remove(elements[1])
        for i, (x, rgb) in enumerate(stops):
            element = elements.new(x) if i else elements[0]
            element.position = x
            element.color = (*rgb, 1.)
        return node.outputs[0]

    def mix(self, a, b, fac, mode="MIX"):
        node = self.node("ShaderNodeMixRGB", Fac=fac, Color1=a, Color2=b)
        node.blend_type = mode
        return node.outputs[0]

    def bump(self, field, distance, strength=.55):
        self.connect(self.node("ShaderNodeBump", Height=field, Distance=distance * MM,
                               Strength=strength).outputs[0], "Normal")


def texture(name, width, height):
    img = bpy.data.images.new(name, width, height, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    return img


def write_channels(img, red, green=0., blue=0.):
    pixels = np.empty((*red.shape, 4), np.float32)
    pixels[..., 0] = red
    pixels[..., 1] = green
    pixels[..., 2] = blue
    pixels[..., 3] = 1.
    img.pixels.foreach_set(pixels.ravel())
    img.update()


# The slice and its texture share the same hand-cut outline.
def outline(a):
    c, s = np.cos(a), np.sin(a)
    r = ((c / 55.8)**8 + (s / 45.8)**8)**(-1 / 8)
    y = r * s
    shoulder = np.exp(-((y - 25) / 6)**2)
    crown = np.maximum(s, 0)**5 * (2.3 - 2.2 * np.cos(a * 12))
    return (r + crown - 2.3 * shoulder + .88 * np.sin(5*a + .6) +
            .54 * np.sin(13*a) + .28 * np.cos(21*a) + .17 * np.sin(37*a))


def bread_maps():
    # Packed in-memory texture. Different pore sizes share torn, non-circular
    # edges with the bump map. Nothing displaces the solver's contact plane.
    w, h = 1536, 1344
    ppm = w / 128
    y, x = np.ogrid[:h, :w]
    x = (x.astype("f") + .5 - w/2) / ppm
    y = (y.astype("f") + .5 - h/2) / ppm

    def field(mm):
        def knots(v):
            v = v / mm
            i = np.floor(v).astype(np.int32)
            f = v - i.astype("f")
            return i - i.min(), f*f*(3 - 2*f)
        i, u = knots(x)
        j, v = knots(y)
        p = rng.uniform(-1, 1, (j.max()+2, i.max()+2)).astype("f")
        return ((1-v) * ((1-u)*p[j, i] + u*p[j, i+1]) +
                v * ((1-u)*p[j+1, i] + u*p[j+1, i+1]))

    flecks = field(.18)
    fine = field(.39)
    torn = field(.79)
    grain = rng.uniform(-1, 1, (h, w)).astype("f")
    relief = .07*grain + .12*flecks + .09*fine + .08*torn
    cavities = np.zeros((h, w), "f")
    for count, lo, hi in [(310, .75, 1.85), (1900, .34, .82), (8300, .12, .36)]:
        for cx, cy, size, aspect, angle in rng.uniform(
                (4, 4, lo, .38, 0), (w-4, h-4, hi, 1., pi), (count, 5)):
            r = size * ppm
            patch = np.s_[max(0, int(cy-1.5*r)):min(h, int(cy+1.5*r+1)),
                          max(0, int(cx-1.5*r)):min(w, int(cx+1.5*r+1))]
            yy, xx = np.ogrid[patch]
            u, v = (xx-cx)/r, (yy-cy)/r
            a, b = cos(angle), sin(angle)
            d = np.sqrt((u*a + v*b)**2 + ((v*a - u*b)/aspect)**2)
            depth = np.clip(1.24 - d + 1.5*relief[patch], 0, 1)
            np.maximum(cavities[patch], depth, out=cavities[patch])

    ring = np.hypot(x, y) / outline(np.arctan2(y, x))
    mottling = field(3.2)
    roast = .12*field(12) + .105*mottling + .07*field(1.65)
    edge = np.clip((ring - .88 + .018*mottling + .012*torn) * 12, 0, 1)
    # Broken browning from the hot ridges of the griddle.
    ridges = np.maximum(np.cos((y + .29*x + .44*mottling) * .50), 0)**6
    roast -= ridges * np.clip(.10 + .21*mottling + .12*torn, 0, .21)
    lip = np.exp(-((cavities-.12)/.08)**2) * .06
    color = .645 + roast + relief + lip - .43*cavities - .31*edge
    height = .66 + relief + lip - .66*cavities
    image = texture("Cut sourdough | roast, pore relief", w, h)
    write_channels(image, np.clip(color, 0, 1), np.clip(height, 0, 1))
    return image


wet = texture("Surface moisture", 512, 448)


def update_moisture(verts):
    # Project actual contact samples only. The short capillary fringe changes
    # albedo and roughness, never the mesh, footprint or volume of ketchup.
    points = verts[verts[:, 2] < .24, :2]
    mask = np.zeros((448, 512), "f")
    if len(points):
        u, v = np.floor(points*4 + (256, 224)).astype(np.int32).T
        good = (u >= 0) & (u < 512) & (v >= 0) & (v < 448)
        mask[v[good], u[good]] = 1.
        for axis in (0, 1):
            mask = np.maximum(mask, np.maximum(np.roll(mask, 1, axis), np.roll(mask, -1, axis)))
        for axis in (0, 1) * 4:
            mask = .5*mask + .25*(np.roll(mask, 1, axis) + np.roll(mask, -1, axis))
    write_channels(wet, mask)


def toast():
    crumb = Finish("Butter toast", (.7, .4, .1), .74, ior=1.4, sss=.075, depth=.38)
    uv = crumb.vector("MULTIPLY", crumb.xyz, (1/128, 1/112, 0))
    uv = crumb.vector("ADD", uv, (.5, .5, 0))

    def read(img):
        node = crumb.node("ShaderNodeTexImage", Vector=uv)
        node.image = img
        return crumb.node("ShaderNodeSeparateXYZ", Vector=node.outputs[0]).outputs

    maps = read(bread_maps())
    damp = read(wet)[0]
    gold = crumb.ramp(maps[0], [
        (.02, (.043, .009, .002)), (.24, (.149, .036, .006)),
        (.39, (.324, .101, .017)), (.54, (.55, .231, .05)),
        (.67, (.77, .43, .146)), (.81, (.90, .65, .345)), (1, (.97, .81, .55))])
    crumb.connect(crumb.mix(gold, (.58, .32, .21, 1.), damp, "MULTIPLY"), "Base Color")
    crumb.connect(crumb.ramp(damp, [(0, (.72,)*3), (1, (.34,)*3)]), "Roughness")
    crumb.bump(maps[1], .51, .75)
    crust = Finish("Blistered crust", (.25, .07, .01), .62)
    grain = crust.vector("MULTIPLY", crust.xyz, (.48, .48, 1.32))
    n = crust.mix(crust.noise(.35, 4, .48, grain), crust.noise(2.7), .38)
    crust.connect(crust.ramp(n, [(.27, (.058, .009, .002)), (.44, (.22, .047, .006)),
                                 (.56, (.40, .119, .016)), (.73, (.79, .381, .095))]), "Base Color")
    crust.bump(n, .67, .82)
    count = 512
    a = np.arange(count) * 2*pi/count
    radius = outline(a)
    rings = []
    for i, (dz, inset) in enumerate([(-17, 2.8), (-16.9, 1.6), (-16.4, .68), (-15.4, .14),
                                     (-14, 0), (-11, -.24), (-8, .02), (-5, .1), (-3, -.11),
                                     (-1.6, .14), (-.7, .61), (-.22, 1.32), (0, 2.1), (0, 2.65)]):
        r = radius - inset + .12*np.sin(67*a + dz*.23) + rng.normal(0, .085, count)
        z = dz + rng.uniform(-1, 1, count) * min(.21, -dz*.31, (17+dz)*.25)
        rings.append(np.stack([r*np.cos(a), r*np.sin(a), z], axis=1))
    faces = grid(len(rings), count, True)
    faces.append(list(reversed(range(count))))
    mesh("Hand-cut crust", rings, faces, crust.mat)
    # A flat triangle fan avoids concave ngon tessellation at the shoulders.
    points = np.vstack([rings[-1], (0, 0, 0)])
    mesh("Toasted cut face", points, [[count, i, (i+1) % count] for i in range(count)], crumb.mat)
    return crust.mat


def setting():
    oak = Finish("Oiled elm", (.21, .083, .018), .44, .07)
    # Warp long fibres with the same low-frequency field as the larger rings.
    warp = oak.noise(.029, 3., .33)
    offset = oak.vector("MULTIPLY", warp, (8, 13, 1))
    wood = oak.vector("ADD", oak.xyz, offset)
    broad = oak.vector("MULTIPLY", wood, (.022, .29, .34))
    fine = oak.vector("MULTIPLY", wood, (.145, 3.6, 1))
    rays = oak.noise(1., 2, .26, fine)
    streak = oak.mix(oak.noise(.53, 4., .23, broad), rays, .32)
    oak.connect(oak.ramp(streak, [(.24, (.046, .012, .004)), (.40, (.129, .041, .011)),
                                   (.56, (.267, .114, .039)), (.73, (.44, .239, .103))]), "Base Color")
    oak.bump(rays, .105)
    table = mesh("Breakfast table", [(-550, -550, -25), (550, -550, -25), (550, 550, -25),
                                     (-550, 550, -25)], [[0, 1, 2, 3]], oak.mat)
    table.rotation_euler.z = .29

    cloth = Finish("Washed flax", (.6, .58, .53), .85)
    cloth.p.inputs["Sheen Weight"].default_value = .19
    warp = cloth.vector("MULTIPLY", cloth.xyz, (4, .28, 1))
    weft = cloth.vector("MULTIPLY", cloth.xyz, (.33, 4.4, 1))
    weave = cloth.mix(cloth.noise(1., 2., coord=warp), cloth.noise(1., 2., coord=weft), .5)
    cloth.bump(weave, .19, .88)
    u = cloth.node("ShaderNodeSeparateXYZ", Vector=cloth.xyz).outputs[0]
    u = cloth.vector("MULTIPLY", u, (.025,)*3)
    u = cloth.node("ShaderNodeSeparateXYZ", Vector=u).outputs[0]
    flax, blue = (.71, .65, .53), (.03, .118, .139)
    bands = cloth.ramp(u, [(0, flax), (.16, flax), (.17, blue), (.20, blue), (.21, flax),
                           (.26, flax), (.27, blue), (.40, blue), (.41, flax), (.46, flax),
                           (.47, blue), (.49, blue), (.50, flax)])
    cloth.connect(cloth.mix(bands, weave, .35, "MULTIPLY"), "Base Color")
    x, y = np.meshgrid(np.r_[0, .27, .52, 1., 2., 3., np.linspace(4, 240, 160)],
                       np.linspace(-310, 310, 104))
    z = -23.93 + .32*np.cos(x*.3 + np.cos(.034*y)) + .25*np.sin(.08*y+.13*x)
    z += .54*np.exp(-((x-1.5)/1.6)**2) - 1.6*np.exp(-x*4)
    napkin = mesh("Folded ticking", np.stack([x+.65*np.sin(.06*y), y, z], axis=2),
                  grid(*x.shape), cloth.mat, pos=(-82, 0, 0))
    napkin.rotation_euler.z = pi - .46

    glaze = Finish("Ivory stoneware", (.76, .72, .622), .235, .19)
    salt = glaze.noise(1.63, 1.5)
    glaze.connect(glaze.ramp(salt, [(.145, (.14, .064, .025)), (.196, (.714, .66, .55)),
                                     (.78, (.81, .78, .692))]), "Base Color")
    glaze.bump(glaze.noise(.36), .022, .33)
    rim = Finish("Petrol slip", (.029, .093, .108), .25, .25)
    rim.connect(rim.ramp(rim.noise(.31, 3), [(.21, (.009, .041, .054)),
                                             (.76, (.047, .169, .166))]), "Base Color")
    rim.bump(rim.noise(1.33), .034)
    clay = Finish("Iron wash", (.252, .094, .032), .31, .09)
    profile = [(0, -21.3), (42, -21.3), (46, -21.7), (47, -22.35),
               (47.6, -24.4), (48.1, -25), (51.4, -25), (52, -24.63), (52.7, -22),
               (54, -21.8), (68, -21.3), (74, -20.85), (81, -19.25), (87, -16.6),
               (93.2, -12), (95, -10.27), (95.65, -9), (95.7, -8.15), (95.3, -7.43),
               (94.72, -7.07), (94.28, -7.01), (93.6, -7.15), (92.9, -7.52),
               (90.6, -9.07), (89.6, -9.85), (89.1, -10.24), (88.6, -10.63),
               (85, -13.2), (81, -15.35), (77, -16.6), (74, -17), (69, -17), (0, -17)]
    plate = lathe("Thrown snack plate", profile, glaze.mat, n=256)
    plate.data.materials.append(rim.mat)
    plate.data.materials.append(clay.mat)
    idx = np.zeros(len(plate.data.polygons), np.int32)
    for i in (16, 17, 18, 19, 20, 21, 22, 23, 25):
        idx[(i-1)*256:i*256] = 2 if i in (18, 19) else 1
    plate.data.polygons.foreach_set("material_index", idx)


def scatter(dark):
    light = Finish("Loose crumb", (.69, .323, .072), .78)
    light.bump(light.noise(3.), .21)
    # Batch irregular fragments into two meshes on the flat plate well.
    parts = [([], []), ([], [])]
    for cx, cy, count in [(-35, -56, 19), (10, -57, 9), (40, -51, 12), (-62, 8, 13),
                          (-57, -30, 6), (49, 44, 7), (62, -28, 7), (2, 53, 5)]:
        for _ in range(count):
            x, y = rng.normal([cx, cy], [5, 3])
            r = rng.uniform(.22, 1.14)**1.5
            dist = np.hypot(x, y)
            gap = dist - outline(np.arctan2(y, x))
            if dist > 72 or gap < 2:
                continue
            v, f = parts[int(rng.random() < .52)]
            a = rng.uniform(0, 2*pi)
            start = len(v)
            for h, scale in [(.0, .64), (.53, 1.), (1.12, .49)]:
                for j in range(6):
                    t = j*pi/3 + .32*h
                    u = cos(t)*scale*rng.uniform(.74, 1.26)
                    w = sin(t)*scale*rng.uniform(.43, .88)
                    v.append((x + r*(u*cos(a)-w*sin(a)), y + r*(u*sin(a)+w*cos(a)),
                              -17 + r*h*rng.uniform(.78, 1.16)))
            f.extend((np.asarray(grid(3, 6, True)) + start).tolist())
            f.append(list(range(start+12, start+18)))
    for (v, f), material in zip(parts, (light.mat, dark)):
        mesh("Crust flakes", v, f, material)


def garnish():
    basil = Finish("Fresh basil", (.062, .19, .009), .47, .04, sss=.13, depth=.36)
    basil.connect(basil.ramp(basil.noise(.72, 3), [(.24, (.022, .081, .004)),
                                                   (.73, (.106, .277, .017))]), "Base Color")
    basil.bump(basil.noise(3.), .086)
    vein = Finish("Midrib", (.168, .276, .034), .54)
    # A small picked sprig at the right of the plate. Ribbed blades fold
    # along the midrib, then roll back at the edges.
    for k, (x, y, angle, length, width, lift) in enumerate([
            (62, -6, 1.68, 22, 5.8, 0), (61.6, -6.3, -.91, 15, 4.45, .45),
            (62.4, -5.8, .59, 13.4, 4.37, 1.3)]):
        s, u = np.meshgrid(np.linspace(0, 1, 41),
                           np.r_[np.linspace(-1, -.23, 6), -.066, -.022, 0,
                                 .022, .066, np.linspace(.23, 1, 6)])
        swell = np.sin(s*pi)**.76
        v = width*u*(.017 + swell*(1.19-.45*s))*(1+.039*np.sin(49*s+u))
        t = s*length
        ribs = np.cos(36*s-5*np.abs(u)+.3*k)
        z = -17 + (1.9 + lift)*swell + .39*s**5 + .32*np.sin(t*.48)*u
        z += swell*(1.06*np.abs(u) - 1.52*u*u + .17*ribs*np.abs(u)**.47)
        z += .145*np.exp(-(u/.056)**2)
        xyz = np.stack([x + t*cos(angle)-v*sin(angle),
                        y + t*sin(angle)+v*cos(angle), z], axis=2)
        leaf = mesh("Basil tip", xyz, grid(*s.shape), basil.mat)
        leaf.data.materials.append(vein.mat)
        stripes = np.abs(u[:-1, :-1]+u[1:, 1:]) < .05
        leaf.data.polygons.foreach_set("material_index", stripes.astype(np.int32).ravel())
    a, t = np.meshgrid(np.arange(10)*pi/5, np.linspace(-4.2, 1.25, 10))
    stem = np.stack([62 + .89*t - .14*np.cos(a), -6 + .46*t + .28*np.cos(a),
                     -16.69 + .31*np.sin(a)], axis=2)
    mesh("Basil stem", stem, grid(*t.shape, wrap=True), vein.mat)


def dispenser(radius, sauce):
    head = place("Outlet", parent=root)
    head.rotation_euler.z = -.60
    cap = Finish("Vanilla polypropylene", (.68, .45, .155), .298, .12, sss=.085, depth=.65)
    cap.bump(cap.noise(4.8, 2), .018, .33)
    resin = Finish("Vermilion squeeze bottle", (.431, .012, .005), .32, .14)
    resin.bump(resin.noise(2.1), .024, .38)
    collar = Finish("Oxblood snap ring", (.184, .0045, .0019), .25, .16)
    # Annular face, rounded lip and continuous inner bore. Only the recessed
    # surface inside the nozzle is static. All emerging sauce comes from NPZ.
    lathe("Open dispensing tip", [
        (radius, 16.7), (radius, .17), (radius+.04, .045), (radius+.16, 0),
        (3.59, 0), (3.76, .09), (3.85, .27), (3.86, .59), (3.80, .88),
        (3.82, 1.3), (4.18, 3.2), (6.61, 14.36), (6.91, 15.23),
        (7.45, 15.72), (8.2, 15.94), (12.85, 16.1), (13.48, 16.27),
        (13.98, 16.68), (14.1, 17.02), (14.1, 17.65), (14., 17.82),
        (13.9, 18.0), (13.9, 26.42), (14.1, 26.64), (14.1, 27.1),
        (13.98, 27.39), (13.44, 27.63), (radius, 27.63), (radius, 16.7)
    ], cap.mat, head)
    lathe("Recessed sauce", [(0, .12), (radius, .12)], sauce, head)

    def knurl(r, z, a):
        w = np.clip(np.minimum(z - 17.84, 26.66 - z)/.48, 0, 1)
        return r + w * .34 * (.5 + .5*np.cos(72*a))**1.35

    lathe("Fine cap flutes", [(13.88, 17.83), (13.97, 18.02), (13.99, 18.33),
                              (13.99, 26.17), (13.97, 26.48), (13.88, 26.66)],
          cap.mat, head, n=432, shape=knurl)
    lathe("Snap bead", [(11.5, 27.4), (13.4, 27.65), (13.61, 27.88), (13.64, 28.31),
                        (13.44, 28.55), (12.48, 28.58)], collar.mat, head)
    lathe("Tamper band", [(12, 28.56), (13.42, 28.58), (13.83, 28.79), (13.91, 29.54),
                          (13.73, 29.83), (12.4, 29.89)], cap.mat, head)

    profile = [(0, 28), (12.7, 28), (12.8, 30.16), (13.28, 30.57),
               (14.8, 31.06), (16.74, 32.1), (18.06, 33.24), (19.08, 34.57),
               (19.68, 36.18), (19.93, 37.8), (20, 39)]
    profile += [(20, z) for z in np.linspace(41.5, 76.5, 61)]
    profile += [(20, 113), (19.88, 115), (19.4, 116.5), (18.46, 117.55),
                (17.21, 118), (15, 118), (13.6, 117.6), (12.2, 117), (0, 117)]
    body = lathe("Flexible sleeve", profile, resin.mat, head, n=192)
    # Separate raised parting lines stretch with the same surface as the bottle.
    seam_profile = [(r, z) for r, z in profile if 30.57 <= z <= 116.5]
    seams = []
    for sign in (-1, 1):
        pts = [[(sign*(r+offset), sign*y, z)
                for y, offset in [(-.23, -.04), (-.115, .076), (0, .11), (.115, .076), (.23, -.04)]]
               for r, z in seam_profile]
        seams.append(mesh("Mould seam", pts, grid(len(pts), 5), resin.mat, head))
    skins = []
    for part in (body, *seams):
        rest = np.empty((len(part.data.vertices), 3), "f")
        part.data.vertices.foreach_get("co", rest.ravel())
        shoulder = np.clip((np.abs(rest[:, 2]-59.) - 10.5) / 7., 0., 1.)
        blend = .5 + .5*np.cos(pi*shoulder)
        skins.append((part.data, rest, blend))

    def move(pose):
        x, y, z, d = pose
        head.location = (x, y, z)
        for data, rest, blend in skins:
            coords = rest.copy()
            coords[:, 0] *= 1 + .45*d*blend/20
            coords[:, 1] *= 1 - d*blend/20
            data.vertices.foreach_set("co", coords.ravel())
            data.update()
    return move


def window(name, pos, size, watts, tint, target=(0, 0, 0)):
    light = bpy.data.lights.new(name, "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y = size[0]*MM, size[1]*MM
    light.energy = watts
    light.color = tint
    obj = place(name, light, pos=Vector(pos)*MM)
    obj.rotation_euler = (Vector(target)-Vector(pos)).to_track_quat("-Z", "Y").to_euler()


def studio():
    # Rear three-quarter daylight for a grazing highlight on the menisci,
    # a nearby pale wall to open the crust, and a narrow cool return.
    window("Sunlit window", (-178, 119, 197), (145, 202), 1.40, (1., .811, .594))
    window("Sky reflection", (125, 136, 123), (121, 40), .39, (.805, .91, 1.))
    window("Muslin bounce", (62, -216, 140), (242, 180), .61, (1., .915, .808))
    window("Window jamb", (-154, -50, 83), (24, 147), .123, (1., .898, .754))
    lens = bpy.data.cameras.new("77 mm macro")
    lens.lens = 77
    lens.sensor_width = 36
    lens.clip_start, lens.clip_end = .008, 4
    lens.dof.use_dof = True
    lens.dof.aperture_fstop = 21.
    cam = place("Dolly", lens)
    scene.camera = cam

    def shot(frame):
        t = frame/143
        ease = t*t*(3 - 2*t)
        span = 154 - 15*sin(pi*t)**2 + 2*ease
        dist = MM*span*lens.lens/lens.sensor_width
        tip = max(0., min(1., (t-.77)/.23))
        az, el = .26 - .48*ease, .48 + .18*ease + .23*tip*tip*(3.-2.*tip)
        target = Vector((-5.2*cos(2*pi*t), -3 + 6*ease, 9.7 - 4.1*ease))*MM
        ray = Vector((cos(el)*sin(az), -cos(el)*cos(az), sin(el)))
        cam.location = target + ray*dist
        cam.rotation_euler = (-ray).to_track_quat("-Z", "Y").to_euler()
        lens.dof.focus_distance = dist + .002
    return shot


def update_sauce(obj, verts, faces):
    data = obj.data
    data.clear_geometry()
    if len(faces):
        # Bulk copy triangles exactly as saved, including isolated droplets.
        data.vertices.add(len(verts))
        data.vertices.foreach_set("co", np.ascontiguousarray(verts, np.float32).ravel())
        data.loops.add(3*len(faces))
        data.loops.foreach_set("vertex_index", np.ascontiguousarray(faces, np.int32).ravel())
        data.polygons.add(len(faces))
        data.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32)*3)
        data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    data.update(calc_edges=True)
    update_moisture(verts)


def main():
    frames = range(int(first), int(stop))
    if os.environ.get("STILLS"):
        frames = [int(v) for v in os.environ["STILLS"].split(",") if v.strip()]
    if not frames:
        return
    with np.load(out / f"{frames[0]:04d}.npz") as record:
        radius = float(record["r"])
    setting()
    scatter(toast())
    garnish()
    sauce = Finish("Tomato ketchup", (.475, .011, .0024), .199, .19, 1.375, .17, .48)
    sauce.p.inputs["Coat IOR"].default_value = 1.37
    sauce.p.inputs["Coat Roughness"].default_value = .115
    moving = place("Ketchup | solver surface", bpy.data.meshes.new("Ketchup"), root)
    moving.data.materials.append(sauce.mat)
    move = dispenser(radius, sauce.mat)
    shot = studio()
    for frame in frames:
        with np.load(out / f"{frame:04d}.npz") as record:
            move(record["pose"])
            update_sauce(moving, record["verts"], record["faces"])
        shot(frame)
        render.filepath = str(out / "frames" / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

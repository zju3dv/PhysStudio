"""Blender 4.2.9, Cycles / OptiX. Render the two simulated suspension profiles.

blender -b -P render_oobleck.py -- oobleck OUTDIR 0 144 1080 20
All machining dimensions and solver coordinates below are millimetres.
"""
import os
import sys
from pathlib import Path
from math import cos, sin, pi, radians, atan2, hypot
from functools import lru_cache

import bpy
import numpy as np
from mathutils import Vector, Quaternion


case, folder, start, end, width, samples = sys.argv[sys.argv.index('--') + 1:]
if case != 'oobleck':
    raise ValueError('render_oobleck.py expects oobleck')
out = Path(folder)
(out / 'frames').mkdir(parents=True, exist_ok=True)
frames = range(int(start), int(end))
if os.environ.get('STILLS'):
    frames = [int(v) for v in os.environ['STILLS'].split(',')]

MM = 0.001
BORE, TOOL, FLOOR = 48.0, 18.0, -39.0
CENTRES = (-56.0, 56.0)
ORIGIN = (0., 0., 0.)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
devices = bpy.context.preferences.addons['cycles'].preferences
devices.compute_device_type = 'OPTIX'
devices.get_devices()
for dev in devices.devices:
    dev.use = dev.type == 'OPTIX'
if not any(dev.use and dev.type == 'OPTIX' for dev in devices.devices):
    raise RuntimeError('An OptiX GPU is required')
cy = scene.cycles
cy.device = 'GPU'
cy.samples = int(samples)
cy.use_denoising = True
cy.denoiser = 'OPTIX'
cy.max_bounces = 9
cy.transmission_bounces = 8
cy.glossy_bounces = 3
cy.diffuse_bounces = 2
cy.caustics_reflective = False
cy.caustics_refractive = False
cy.sample_clamp_indirect = 5.
scene.render.use_persistent_data = True
scene.render.resolution_x = scene.render.resolution_y = int(width)
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.fps = 24
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.world = bpy.data.worlds.new('Skylight')
scene.world.use_nodes = True
background = scene.world.node_tree.nodes['Background']
background.inputs['Color'].default_value = (.76, .865, 1., 1.)
background.inputs['Strength'].default_value = .29


def material(name, color, roughness, metal=0., ior=1.48, coat=0.,
             grain=None, relief=0., scatter=0.):
    """Local grain in cycles/mm. Relief and scatter distances in mm."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    node, link = tree.nodes.new, tree.links.new
    bsdf = tree.nodes.get('Principled BSDF')
    p = bsdf.inputs
    p['Base Color'].default_value = (*color, 1.)
    p['Roughness'].default_value = roughness
    p['Metallic'].default_value = metal
    p['IOR'].default_value = ior
    if coat:
        p['Coat Weight'].default_value = coat
        p['Coat Roughness'].default_value = .083
        p['Coat IOR'].default_value = 1.36
    if scatter:
        p['Subsurface Weight'].default_value = .32
        p['Subsurface Scale'].default_value = scatter * MM
        p['Subsurface Radius'].default_value = (1., .86, .67)
    if grain:
        scale = node('ShaderNodeVectorMath')
        scale.operation = 'MULTIPLY'
        scale.inputs[1].default_value = grain
        link(node('ShaderNodeTexCoord').outputs['Object'], scale.inputs[0])
        noise = node('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 1.
        noise.inputs['Detail'].default_value = 2.
        link(scale.outputs[0], noise.inputs['Vector'])
        ramp = node('ShaderNodeMapRange')
        ramp.inputs['To Min'].default_value = roughness * .62
        ramp.inputs['To Max'].default_value = roughness * 1.38
        link(noise.outputs['Fac'], ramp.inputs['Value'])
        link(ramp.outputs['Result'], p['Roughness'])
        if relief:
            bump = node('ShaderNodeBump')
            bump.inputs['Distance'].default_value = relief * MM
            bump.inputs['Strength'].default_value = .37
            link(noise.outputs['Fac'], bump.inputs['Height'])
            link(bump.outputs['Normal'], p['Normal'])
    return mat


def borosilicate():
    mat = bpy.data.materials.new('Low iron borosilicate')
    mat.use_nodes = True
    tree = mat.node_tree
    node, link = tree.nodes.new, tree.links.new
    glass = node('ShaderNodeBsdfGlass')
    glass.inputs['IOR'].default_value = 1.473
    glass.inputs['Color'].default_value = (.973, .995, .994, 1.)
    glass.inputs['Roughness'].default_value = .022
    # Direct light through the cell without noisy refractive caustics.
    mix = node('ShaderNodeMixShader')
    link(node('ShaderNodeLightPath').outputs['Is Shadow Ray'], mix.inputs[0])
    link(glass.outputs[0], mix.inputs[1])
    link(node('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[2])
    link(mix.outputs[0], tree.nodes['Material Output'].inputs['Surface'])
    return mat


glass = borosilicate()
contact = bpy.data.materials.new('Optically coupled wet wall')
contact.use_nodes = True
contact.node_tree.links.new(contact.node_tree.nodes.new('ShaderNodeBsdfTransparent').outputs[0],
                            contact.node_tree.nodes['Material Output'].inputs['Surface'])
starch = material('Hydrated starch', (.855, .809, .694), .145, ior=1.36,
                  coat=.24, scatter=.65, grain=(1.7, 1.7, 1.7), relief=.006)
# At the wet glass boundary the index step is glass to suspension, without air.
bulk = material('Suspension against glass', (.84, .798, .697), .21, ior=1.08)
bench = material('Ash grey laboratory epoxy', (.365, .408, .428), .46,
                 grain=(.84, .84, .84), relief=.049)
frame_mat = material('Blue grey hard anodise', (.072, .117, .158), .34, .69,
                     grain=(.18, 5., 4.))
silver = material('Bead blasted aluminium', (.54, .595, .635), .32, .81,
                  grain=(3., 3., 3.), relief=.008)
turned = material('Turned 316L', (.63, .675, .71), .224, .97, grain=(.14, .14, 8.))
chrome = material('Ground shaft', (.685, .735, .765), .12, .985, grain=(3., 3., .11))
dark = material('Black oxide', (.042, .056, .069), .235, .78)
rubber = material('Nitrile', (.011, .015, .021), .42)
ink = material('Fired enamel', (.033, .074, .101), .32)
accents = (
    material('Marine blue anodise', (.013, .223, .49), .252, .54, coat=.22),
    material('Vermilion anodise', (.805, .121, .023), .261, .52, coat=.22),
)


def mount(name, data=None, pos=ORIGIN, parent=None):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = pos
    return obj


# Keep local shader and modelling coordinates in mm, world optics in metres.
stage = mount('Bench assembly')
stage.scale = (MM,) * 3


def mesh(name, points, faces, mat, pos, parent=stage, smooth=True):
    data = bpy.data.meshes.new(name)
    if isinstance(points, np.ndarray):
        points = points.tolist()
    data.from_pydata(points, [], faces)
    data.materials.append(mat)
    if smooth:
        data.polygons.foreach_set('use_smooth', np.ones(len(faces), np.bool_))
    data.update()
    return mount(name, data, pos, parent)


def block(name, pos, size, mat, edge=.5, parent=stage):
    x, y, z = np.array(size) / 2.
    corners = [(-x,-y,-z), (x,-y,-z), (x,y,-z), (-x,y,-z),
               (-x,-y,z), (x,-y,z), (x,y,z), (-x,y,z)]
    faces = [(3,2,1,0), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)]
    obj = mesh(name, corners, faces, mat, pos, parent, False)
    if edge:
        bevel = obj.modifiers.new('Machined edges', 'BEVEL')
        bevel.width = edge
        bevel.segments = 3
        bevel.harden_normals = True
        obj.modifiers.new('Face normals', 'WEIGHTED_NORMAL')
    return obj


@lru_cache(None)
def circle(n):
    a = np.arange(n) * (2. * pi / n)
    return np.column_stack((np.cos(a), np.sin(a)))


def coordinates(profile, n):
    rz = np.asarray(profile, dtype=float)
    ring = rz[1:-1] if rz[0, 0] == 0 else rz
    vertices = np.empty((len(ring), n, 3), dtype=np.float32)
    vertices[:, :, :2] = ring[:, None, :1] * circle(n)
    vertices[:, :, 2] = ring[:, None, 1]
    flat = vertices.reshape(-1, 3)
    if rz[0, 0] == 0:
        flat = np.vstack(([0., 0., rz[0, 1]], flat, [0., 0., rz[-1, 1]]))
    return flat


@lru_cache(None)
def topology(rows, n, axis, closed):
    # One vertex per pole, shared azimuthal seam, outward winding.
    offset = int(axis)
    count = (rows - 2 * offset) * n
    i = np.arange(count if closed else count - n)
    j = np.where(i % n == n - 1, i + 1 - n, i + 1)
    faces = (np.column_stack((i, j, (j+n) % count, (i+n) % count)) + offset).tolist()
    if axis:
        bottom = [[0, 1+(k+1)%n, 1+k] for k in range(n)]
        top = [[count+1, count-n+1+k, count-n+1+(k+1)%n] for k in range(n)]
        faces = bottom + faces + top
    return faces


def lathe(name, pos, profile, mat, parent=stage, n=96, closed=False, smooth=True):
    axis = profile[0][0] == 0
    assert axis == (profile[-1][0] == 0)
    return mesh(name, coordinates(profile, n), topology(len(profile), n, axis, closed),
                mat, pos, parent, smooth)


def drum(name, pos, r, height, mat, b=.2, parent=stage, n=72):
    h = height * .5
    b = min(b, .8*h, .4*r)
    profile = [(0,-h), (r-b,-h), (r-.293*b,-h+.293*b), (r,b-h)]
    if h > 2*b:
        profile += [(r, 1.4*b-h), (r,h-1.4*b)]
    profile += [(r,h-b), (r-.293*b,h-.293*b), (r-b,h), (0,h)]
    return lathe(name, pos, profile, mat, parent, n)


def collar(name, pos, inner, outer, height, mat, b=.15, parent=stage, n=80):
    h = height * .5
    b = min(b, .42*(outer-inner), .8*h)
    profile = [(inner+b,-h), (outer-b,-h), (outer,-h+b)]
    if h > 2*b:
        profile += [(outer, 1.4*b-h), (outer,h-1.4*b)]
    profile += [(outer,h-b), (outer-b,h), (inner+b,h), (inner,h-b), (inner,b-h)]
    return lathe(name, pos, profile, mat, parent, n, closed=True)


def screw(pos, radius, parent=stage, front=False):
    # Flush cap with a counterbore and a dark six-sided key socket.
    x, y, z = pos
    for depth, r, length, mat, n in ((.02, 1.14, .07, rubber, 28),
                                     (.08, .94, .18, turned, 28),
                                     (.18, .53, .04, rubber, 6)):
        p = (x, y-depth*radius, z) if front else (x, y, z+depth*radius)
        obj = drum('Socket fastener', p, r*radius, length*radius, mat, .07*radius, parent, n)
        if front:
            obj.rotation_euler.x = pi / 2.


def stripe(parent, radius, angle, length, z, thickness, mat):
    a = np.linspace(angle - .5*length/radius, angle + .5*length/radius, 12)
    verts = [(radius*sin(u), -radius*cos(u), h) for h in (z, z+thickness) for u in a]
    faces = [(j, j+1, j+13, j+12) for j in range(11)]
    mesh('Scale division', verts, faces, mat, ORIGIN, parent)


def foundation():
    block('Laboratory worktop', (0, 0, -84), (1800, 1700, 36), bench, 3.)
    block('Sole plate', (0, 14, -53.5), (236, 153, 13), frame_mat, 2.3)
    block('Lower reveal', (0, 14, -60.7), (231, 148, 1.4), dark, .55)
    for sign in (-1, 1):
        for y in (-49, 76):
            drum('Isolation mount', (sign*102, y, -63.7), 10., 4.6, rubber, .65)
        for y in (-51, 53):
            screw((sign*107, y, -47), 3.)
        x = sign * 56.
        drum('Levelled seat', (x, 0, -46), 53.5, 2., turned, .3)
        drum('Sample pad', (x, 0, -44.25), 50.6, 1.5, rubber)
        collar('Locating lip', (x, 0, -42.9), 50.96, 53.5, 4.2, frame_mat, .32, n=160)
        collar('Seat chamfer', (x, 0, -41.1), 52.7, 53.54, .38, turned, .08, n=160)
    # A short run of optical breadboard mounting holes down the centre line.
    for y in (-50, 50, 75):
        drum('Bored mounting point', (0, y, -46.98), 2.8, .07, dark, .025, n=24)
        collar('Countersink', (0, y, -46.92), 2.7, 3.3, .13, silver, .04, n=32)


def guide(x, sign, accent):
    """Rail on a slotted column, locked saddle, overhung bearing cartridge."""
    u = sign * 89.
    block('Column foot', (u, 71, -42.5), (42, 35, 9), silver, 1.2)
    block('Column', (u, 75, 82), (28, 24, 240), frame_mat, 1.25)
    for s in (-1, 1):
        screw((u+s*16.4, 59, -38), 2.65)
        block('T-slot', (u+s*10, 62.98, 82), (3.1, .14, 239), rubber, .06)
        block('Side slot', (u+s*14, 75, 82), (.12, 6., 239), dark, .05)
    block('Hardened guide rail', (u, 60.5, 82), (13, 5, 233), turned, .56)
    block('Guide datum', (u, 57.92, 82), (6.8, .26, 233), silver, .1)
    for z in range(-22, 182, 28):
        if abs(z-101) > 21:
            screw((u, 57.79, z), 1.9, front=True)
    block('Linear carriage', (u, 56., 101), (26, 13, 34), dark, 1.)
    for z in (83., 119.):
        block('Wiper seal', (u, 56., z), (25.7, 12.7, 2.1), rubber, .42)
    block('Saddle plate', (u, 48., 101), (30, 7., 31.), silver, .86)
    for dx in (-10, 10):
        for dz in (-10.6, 10.6):
            screw((u+dx, 44.5, 101+dz), 2.24, front=True)

    arm = mount('Bearing support', None, (x, 0, 101), stage)
    arm.rotation_euler.z = -atan2(u-x, 48.)
    length = hypot(u-x, 48.)
    block('Cantilever', (0, (length+10.)/2., 0), (20, length-10, 14), frame_mat, 1.6, arm)
    block('Milled recess', (0, 32, 6.99), (9., 27, .12), dark, .05, arm)
    for y in (22., 42.):
        screw((0, y, 7.06), 2.46, arm)
    collar('Clamp boss', (x, 0, 101), 10.4, 15.7, 14., frame_mat, .85)
    collar('Linear bush', (x, 0, 99.), 6.08, 10.5, 30., turned, .45)
    collar('Lower dust seal', (x, 0, 84.), 6.04, 10.67, 2., rubber, .24)
    collar('Lane index', (x, 0, 87.1), 10.4, 10.68, 3.1, accent)
    collar('Snap ring', (x, 0, 92.2), 10.4, 11.2, 1.1, dark)
    collar('Retainer flange', (x, 0, 109.55), 10.34, 15.2, 3.1, silver, .36)
    for k in range(4):
        a = pi/4. + k*pi/2.
        screw((x+12.75*cos(a), 12.75*sin(a), 111.1), 1.55)
    collar('Upper scraper', (x, 0, 114.2), 6.04, 10.34, 1.5, rubber)
    collar('Seal spring', (x, 0, 115.), 6.7, 7.34, .38, turned)


def impactor(x, accent):
    p = mount('Moving spindle', None, (x, 0, 0), stage)
    # Ground, flat 36 mm contact face. No oversized trim on the wetted land.
    lathe('Penetrator', ORIGIN, [(0,0), (17.94,0), (18,.06), (18,.13), (18,20.8), (18,20.9),
                                 (17.96,21.), (17.7,21.22), (17.7,27.9),
                                 (18,28.16), (18,30.25), (17.78,30.7),
                                 (17.3,31.), (17.1,31.), (0,31.)], turned, p, 144)
    collar('Anodised ID sleeve', (0,0,24.55), 17.64, TOOL, 6.5, accent, .1, p, 144)
    for z in (20.65, 28.54):
        collar('Witness groove', (0,0,z), 17.94, 18.012, .36, dark, .022, p, 144)
    for i in range(1, 11):
        stripe(p, 18.018, -.09, 6.6 if i % 5 == 0 else 2.6, 2.*i, .29, dark)
    for k in range(6):
        a = k*pi/3.
        screw((14.55*cos(a), 14.55*sin(a), 31), 1.49, p)
    drum('Coupling', (0,0,32.46), 11.8, 2.92, dark, .42, p)
    drum('Collet', (0,0,34.83), 9.83, 1.84, accent, .27, p)
    drum('Shaft shoulder', (0,0,36.2), 8.2, .94, turned, .22, p)
    drum('Sliding shaft', (0,0,144.3), 6., 216., chrome, .14, p, 96)
    return p


SEGMENTS = 192


def vessel(x, sign):
    cell = mount('Sample cell', None, (x, 0, 0), stage)
    # A fire-polished rolled lip. End the glass/air interface at the wet line.
    # The suspension below it directly borders the glass, without an air gap.
    profile = [(0,-43.5), (47.6,-43.5), (48.8,-43.45), (49.7,-43.03),
               (50.35,-42.26), (50.6,-41.32), (50.6,-40.7), (50.6,10.5), (50.6,10.9),
               (50.72,11.48), (50.8,11.94), (50.72,12.46), (50.42,12.91),
               (49.97,13.19), (49.41,13.28), (48.89,13.18), (48.43,12.87),
               (48.13,12.47), (48.,11.96), (48.,11.3), (48.,0.),
               (48.,FLOOR), (0,FLOOR)]
    wall = lathe('Optical cell', ORIGIN, profile, glass, cell, SEGMENTS)
    wall.data.materials.append(contact)
    indices = np.zeros(len(wall.data.polygons), np.int32)
    indices[-2*SEGMENTS:] = 1
    wall.data.polygons.foreach_set('material_index', indices)
    # Calibrated every 25 mL with a long mark every 100 mL.
    for j in range(1, 15):
        length = 10. if j%4 == 0 else (6.4 if j%2 == 0 else 3.3)
        z = FLOOR + j*25000./(pi*BORE**2)
        stripe(cell, 50.66, sign*(.57 + length/101.32), length, z, .42 if j%4 == 0 else .28, ink)
    return cell, wall.data, coordinates(profile, SEGMENTS).astype(np.float32)


def wet_profile(radius, heights, bottom):
    """Floor, outer wall, then the recorded surface from the rim to the axis."""
    cut = int(np.searchsorted(radius, TOOL))
    z = np.array(heights, dtype=float)
    # The contact reconstruction can put a fraction of a mm of meniscus
    # inside the solid. Keep the hidden cap under the flat end of the tool.
    z[:cut] = np.minimum(z[:cut], bottom-.003)
    top = list(zip(radius, z))
    if radius[cut] > TOOL:
        # At contact the steep side of the crater belongs behind the steel
        # silhouette. In air just interpolate the supplied surface.
        edge = z[cut] if z[cut] >= bottom else np.interp(TOOL, radius, z)
        top.insert(cut, (TOOL, edge))
    # Support loops keep the floor and the wet side from rounding the free
    # surface normals. Preserve all free-surface heights, including the rim.
    r, h = top[-1]
    return [(0., FLOOR+.002), (r-.12, FLOOR+.002), (r, FLOOR+.006),
            (r, FLOOR+.12), (r, h-.028)] + top[::-1]


def update_mesh(data, vertices):
    data.vertices.foreach_set('co', np.ascontiguousarray(vertices, dtype=np.float32).ravel())
    data.update()


class Lane:
    def __init__(self, index):
        x = CENTRES[index]
        sign = -1 if index == 0 else 1
        guide(x, sign, accents[index])
        self.piston = impactor(x, accents[index])
        self.cell, self.wall, self.coords = vessel(x, sign)
        self.fluid = None

    def set_sample(self, radius, heights, depth):
        bottom = -float(depth)
        self.piston.location.z = bottom
        # The last two rings precede the floor's single centre vertex.
        self.coords[-2*SEGMENTS-1:-SEGMENTS-1, 2] = heights[-1]
        update_mesh(self.wall, self.coords)
        profile = wet_profile(radius, heights, bottom)
        if self.fluid is None:
            self.fluid = lathe('Suspension', ORIGIN, profile, starch, self.cell, SEGMENTS).data
            self.fluid.materials.append(bulk)
            indices = np.zeros(len(self.fluid.polygons), np.int32)
            indices[:5*SEGMENTS] = 1
            self.fluid.polygons.foreach_set('material_index', indices)
        else:
            update_mesh(self.fluid, coordinates(profile, SEGMENTS))


def lamp(name, pos, aim, size, watts, color, roll=0.):
    light = bpy.data.lights.new(name, 'AREA')
    light.shape = 'RECTANGLE'
    light.size, light.size_y = size[0]*MM, size[1]*MM
    light.energy = watts
    light.color = color
    obj = mount(name, light, Vector(pos)*MM)
    look = (Vector(aim)-Vector(pos)).to_track_quat('-Z', 'Y')
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = look @ Quaternion((0, 0, 1), radians(roll))


def daylight():
    # Broad cross light and two oblique reflected window bars. The narrow
    # sources let even small changes of slope break up a continuous highlight.
    lamp('West window', (-360,-214,460), ORIGIN, (328,417), 5.1, (1.,.928,.831), -12.)
    lamp('Upper transom', (12,372,352), ORIGIN, (462,26), 1.85, (.89,.954,1.), -14.)
    lamp('Lower transom', (12,407,318), ORIGIN, (462,13), .82, (.89,.954,1.), -14.)
    lamp('Tall window', (346,-86,183), ORIGIN, (61,390), 1.26, (.74,.862,1.), 8.)
    lamp('Front bounce', (-99,-428,108), (0,0,8), (288,204), .84, (1.,.986,.955))
    # Off-frame dark reflection cards define both edges of the polished rods.
    for sign in (-1, 1):
        card = block('Flag', (sign*238,-172,123), (1.,116.,410.), rubber, 0.)
        card.rotation_euler.z = -.55*sign
        card.visible_shadow = False


def frame_camera(frame):
    t = frame / 143.
    glide = t*t*(3.-2.*t)
    push = sin(pi*t)**2
    az = radians(-6.2 + 10.7*glide)
    el = radians(36.5 + 3.2*glide + 2.35*push)
    focus = Vector((0., 0., 12.-2.4*push))*MM
    span = (248. - 9.*push - 2.*glide)*MM
    distance = span*camera.data.lens/camera.data.sensor_width
    eye = Vector((cos(el)*sin(az), -cos(el)*cos(az), sin(el)))
    camera.location = focus + distance*eye
    camera.rotation_euler = (-eye).to_track_quat('-Z','Y').to_euler()
    camera.data.dof.focus_distance = distance + .005


foundation()
lanes = [Lane(0), Lane(1)]
daylight()
lens = bpy.data.cameras.new('80 mm macro')
lens.lens = 80.
lens.sensor_width = 36.
lens.clip_start = .01
lens.clip_end = 6.
lens.dof.use_dof = True
lens.dof.aperture_fstop = 16.
camera = mount('Comparison', lens)
scene.camera = camera
for frame in frames:
    with np.load(out / f'{frame:04d}.npz', allow_pickle=False) as data:
        radius = data['surface_r']
        heights = data['surface_z']
        state = data['state']
        for i, lane in enumerate(lanes):
            lane.set_sample(radius, heights[i], state[i, 0])
    frame_camera(frame)
    scene.render.filepath = str(out / 'frames' / f'{frame:04d}.png')
    bpy.ops.render.render(write_still=True)

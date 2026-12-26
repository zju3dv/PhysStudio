"""Macro photography of three connector assemblies from solve.py caches."""
from pathlib import Path
import hashlib
import json
import os
import sys
from math import pi, cos, sin
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Vector

S = .01  # one millimetre on the part, ten on the macro stage
X = (0, pi/2, 0)
Y = (pi/2, 0, 0)
ZERO = (0, 0, 0)
rng = np.random.default_rng(42)


def at(p):
    return Vector(p)*S


def part(name, p=ZERO, parent=None, rot=ZERO, data=None):
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    o.parent = parent
    o.location = at(p)
    o.rotation_euler = rot
    return o


def material(name, rgb, r=.32, metal=0., coat=0., grain=0., glass=0.):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    shader = tree.nodes.get('Principled BSDF')
    def set_input(key, value):
        shader.inputs[key].default_value = value
    set_input('Base Color', (*rgb, 1))
    set_input('Metallic', metal)
    set_input('Roughness', r)
    set_input('Coat Weight', coat)
    set_input('Coat Roughness', .165)
    if grain:
        tex = tree.nodes.new('ShaderNodeTexCoord')
        noise = tree.nodes.new('ShaderNodeTexNoise')
        bump = tree.nodes.new('ShaderNodeBump')
        tree.links.new(tex.outputs['Object'], noise.inputs['Vector'])
        noise.inputs['Scale'].default_value = 1./(S*grain)
        noise.inputs['Detail'].default_value = 2.
        bump.inputs['Strength'].default_value = .17
        bump.inputs['Distance'].default_value = grain*.065*S
        tree.links.new(noise.outputs['Fac'], bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
        spread = tree.nodes.new('ShaderNodeMath')
        spread.operation = 'MULTIPLY_ADD'
        tree.links.new(noise.outputs['Fac'], spread.inputs[0])
        spread.inputs[1].default_value = .17
        spread.inputs[2].default_value = r-.085
        tree.links.new(spread.outputs[0], shader.inputs['Roughness'])
    if glass:
        # Thin dielectric sheet. Split surface reflection from straight
        # transmission to avoid noisy sequences of refractive bounces.
        set_input('Metallic', 1.)
        fresnel = tree.nodes.new('ShaderNodeFresnel')
        fresnel.inputs['IOR'].default_value = 1.48
        reflect = tree.nodes.new('ShaderNodeMath')
        reflect.operation = 'MULTIPLY'
        reflect.inputs[1].default_value = glass
        tree.links.new(fresnel.outputs[0], reflect.inputs[0])
        mix = tree.nodes.new('ShaderNodeMixShader')
        clear = tree.nodes.new('ShaderNodeBsdfTransparent')
        clear.inputs[0].default_value = (.974, .991, 1., 1.)
        tree.links.new(reflect.outputs[0], mix.inputs[0])
        tree.links.new(clear.outputs[0], mix.inputs[1])
        tree.links.new(shader.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], tree.nodes.get('Material Output').inputs[0])
    return m


def geometry(name, vertices, faces, m, p=ZERO, parent=None, rot=ZERO, b=0, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata((np.asarray(vertices)*S).tolist(), [], faces)
    data.materials.append(m)
    data.update()
    obj = part(name, p, parent, rot, data)
    if smooth:
        data.polygons.foreach_set('use_smooth', np.ones(len(faces), dtype=bool))
    if b:
        bevel = obj.modifiers.new('Machined radius', 'BEVEL')
        bevel.width = b*S
        bevel.segments = 4
        bevel.harden_normals = True
        obj.modifiers.new('Planar normals', 'WEIGHTED_NORMAL')
    return obj


def profile(w, h, radius=0., n=8):
    a, b = w/2, h/2
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    if not radius:
        return [(i*a, j*b) for i, j in corners]
    r = min(radius, .9999*min(a, b))
    return [((a-r)*i+r*cos(t), (b-r)*j+r*sin(t))
            for k, (i, j) in enumerate(corners)
            for t in np.linspace(k*pi/2, (k+1)*pi/2, n+1)]


def extrusion(shape, length, m, p, parent, rot, b, axial=False, smooth=False):
    n = len(shape)
    verts = [(z, x, y) if axial else (x, y, z)
             for z in (-length/2, length/2) for x, y in shape]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))]
    faces.extend((i, (i+1)%n, n+(i+1)%n, n+i) for i in range(n))
    obj = geometry('Solid', verts, faces, m, p, parent, rot, b)
    if smooth:
        for face in list(obj.data.polygons)[2:]:
            face.use_smooth = True
    return obj


def box(p, dims, m, b=0, parent=None, rot=ZERO, radius=0):
    return extrusion(profile(*dims[:2], radius), dims[2], m, p, parent, rot, b)


def barrel(p, dims, r, m, parent=None, b=.05):
    return extrusion(profile(*dims[1:], r, 14), dims[0], m, p, parent, ZERO, b, True, True)


def cyl(p, r, h, m, parent=None, rot=ZERO, b=0., n=40):
    shape = [(r*cos(2*pi*i/n), r*sin(2*pi*i/n)) for i in range(n)]
    return extrusion(shape, h, m, p, parent, rot, b, False, n > 8)


def pipe(points, r, m, parent=None):
    data = bpy.data.curves.new('Spline', 'CURVE')
    data.dimensions = '3D'
    data.bevel_depth = r*S
    data.bevel_resolution = 3
    data.use_fill_caps = True
    s = data.splines.new('POLY')
    s.points.add(len(points)-1)
    for item, point in zip(s.points, points):
        item.co = (*at(point), 1.)
    data.materials.append(m)
    return part('Wire', parent=parent, data=data)


def rim(p, profiles, m, parent=None, close=True):
    """Loop of sections (axial position, width, height, corner radius).
    Start outside, travel along +X, then back along the bore."""
    vs = [(x, y, z) for x, w, h, r in profiles for y, z in profile(w, h, r, 12)]
    n = 52
    faces = []
    for k in range(len(profiles) if close else len(profiles)-1):
        a, b = n*k, n*((k+1)%len(profiles))
        faces.extend((a+i, a+(i+1)%n, b+(i+1)%n, b+i) for i in range(n))
    return geometry('Ferrule', vs, faces, m, p, parent, smooth=True)


def screw(p, r, parent=None, rot=ZERO, dark=False):
    mount = part('Recessed drive', p, parent, rot)
    cyl(ZERO, r, .13*r, black, mount, b=.035*r)
    cyl((0, 0, .075*r), .84*r, .12*r, gun if dark else steel, mount, b=.05*r)
    cyl((0, 0, .139*r), .435*r, .016*r, black, mount, n=6)
    cyl((0, 0, .15*r), .3*r, .01*r, gun, mount, n=6)


def light(p, aim, w, h, watts, tint):
    data = bpy.data.lights.new('Stripbox', 'AREA')
    data.energy = watts
    data.shape = 'RECTANGLE'
    data.size, data.size_y = w*S, h*S
    data.color = tint
    o = part('Stripbox', p, data=data)
    o.rotation_euler = (at(aim)-at(p)).to_track_quat('-Z', 'Y').to_euler()


def studio(scale, warmth):
    for p, w, h, power, color in [
        ((-36, -24, 56), 49, 31, 7.8, (1, .91, .81)),
        ((12, 33, 29), 47, 7, 3.5, (.69, .84, 1)),
        ((23, -34, 12), 8, 41, 2.3, (.76, .88, 1)),
        ((-40, 34, 8), 14, 28, 1.7, (1, warmth, .56)),
        ((40, 42, 54), 7, 68, 3.6, (1, 1, 1))]:
        light(np.array(p)*scale, (-6, 0, 0), w*scale, h*scale, power*scale**2, color)


def ease(t, a, b):
    u = max(0., min(1., (t-a)/(b-a)))
    return u*u*(3.-2.*u)


def shot(aim, az, el, width, stop=10.):
    normal = Vector((sin(az)*cos(el), -cos(az)*cos(el), sin(el)))
    distance = width*S*camera.data.lens/36.
    camera.location = at(aim)+distance*normal
    camera.rotation_euler = (-normal).to_track_quat('-Z', 'Y').to_euler()
    camera.data.dof.focus_distance = distance
    camera.data.dof.aperture_fstop = stop


def guide(plug, x, radius, accent, height):
    """C-jaw slide on a cantilever coming in from the far side."""
    for side in [-1, 1]:
        y = side*(radius+.23)
        box((x, y, 0), (3.55, .5, 3.4), rubber, .18, plug)
        box((x, y+side*.91, height*.44), (3.25, 1.4, height+1.8), gun, .24, plug)
        for j in range(4):
            box((x, y+side*1.616, .3+j*.51), (1.98, .06, .16), steel, .025, plug)
    box((x, .7, height), (3.25, radius*2+5, 1.45), gun, .29, plug)
    box((x, .35, height+.68), (2.6, radius*2+3.1, .28), accent, .09, plug)
    for side in [-1, 1]:
        screw((x, side*(radius+.92), height+.83), .75, plug, dark=True)
    # A steel follower slides along the drive head. Its relative stroke
    # comes from the solved mount compression, including the proof pulls.
    box((x, radius+3.39, height), (3.83, 3.14, 2.63), steel, .31, plug)
    screw((x, radius+3.38, height+1.34), .79, plug, dark=True)
    slide = part('Motor slide', parent=plug)
    box((x, radius+7.45, height), (9.12, 2.15, 3.61), gun, .32, slide)
    box((x, radius+7.45, height+1.802), (7.93, .55, .076), accent, .035, slide)
    for d in [-1, 1]:
        cyl((x, radius+5.38, height+d*.77), .349, 8.76, steel, slide, X, .065)
        box((x+d*4.25, radius+5.82, height), (.78, 2.38, 3.08), gun, .18, slide)
        box((x, radius+5.16, height+d*.77), (2.82, 1.21, 1.12), steel, .182, plug)
        cyl((x+d*1.64, radius+35, height), .821, 54, steel, slide, Y)
    box((x, radius+42, height), (5.49, 60, 4.2), gun, .4, slide)
    box((x, radius+42, height+2.09), (2.7, 59, .12), accent, .05, slide)
    return slide


def sample(lead, u):
    """Cubic material interpolation, with a fixed roll guide."""
    p = np.vstack((2*lead[0]-lead[1], lead, 2*lead[-1]-lead[-2]))
    d = (p[2:]-p[:-2])*.5
    i = np.minimum(u.astype(int), len(lead)-2)
    t = (u-i)[:, None]
    delta = lead[i+1]-lead[i]
    b = 3*delta-2*d[i]-d[i+1]
    c = -2*delta+d[i]+d[i+1]
    v = d[i]+t*(2*b+3*t*c)
    v /= np.linalg.norm(v, axis=1)[:, None]
    up = np.cross([0., 1., 0.], v)
    up /= np.linalg.norm(up, axis=1)[:, None]
    return lead[i]+t*(d[i]+t*(b+t*c)), np.cross(v, up), up


def sweep_mesh(n, k, m, smooth=True):
    a = np.arange((n-1)*k)
    b = a+1-(a%k == k-1)*k
    # Along -X, with the section traversed CCW in YZ.
    faces = np.column_stack((a, a+k, b+k, b))
    obj = geometry('Lead', np.zeros((n*k, 3)), faces.tolist(), m, smooth=smooth)
    def write(p):
        obj.data.vertices.foreach_set('co', np.ascontiguousarray(p*S, dtype='f').ravel())
        obj.data.update()
    return write


def cord(usb, jacket):
    u = np.linspace(0., 24., 145)
    phase = np.linspace(0., 2*pi, 48, endpoint=False)
    core = sweep_mesh(len(u), len(phase), jacket)
    if usb:
        # Opposing sets of flattened filament bundles with actual crossover
        # height, not a texture. Each bundle follows material arclength.
        count, steps, sides = 16, 421, 8
        s = np.linspace(0., 60., steps)
        q = np.arange(sides)*2*pi/sides
        strands = []
        silk = [material('Yarn', c, .53, .08, grain=.085) for c in
                [(.115, .153, .187), (.26, .32, .36), (.055, .076, .097)]]
        for sign in (-1, 1):
            for j in range(count):
                a = (sign*s*2*pi/10.7+j*2*pi/count)[:, None]
                wave = sign*np.cos(s*2*pi/10.7*count)[:, None]
                r = 1.69+.064*wave+.075*np.cos(q)
                theta = a+.208*np.sin(q)
                write = sweep_mesh(steps, sides, silk[(j+(sign == 1))%3])
                strands.append((write, (r*np.cos(theta))[..., None], (r*np.sin(theta))[..., None]))
    def update(lead):
        center, y, z = sample(lead, u)
        core(center[:, None]+(1.59 if usb else 2.83)*(y[:, None]*np.cos(phase)[:, None]+z[:, None]*np.sin(phase)[:, None]))
        if usb:
            center, y, z = sample(lead, s/2.5)
            for write, dy, dz in strands:
                write(center[:, None]+y[:, None]*dy+z[:, None]*dz)
    return update


def faceplate(y, width, hole, h, r, m, bevel, depth, wall):
    # A through opening with a turned edge and an independent dark lining.
    # Flat facial quads go to the four outside corners of this cell.
    edge = profile(hole+2*bevel, h+2*bevel, r+bevel, 12)
    corners = profile(width, 6.3)
    verts = [(0, y+u, v) for u, v in edge+corners]
    faces = []
    for i in range(52):
        j = (i+1)%52
        a, b = 52+i//13, 52+j//13
        faces.append((i, j, b) if a == b else (i, j, b, a))
    geometry('Bored frame', verts, faces, m)
    rim((0, y, 0), [(bevel+.06, hole, h, r), (bevel, hole, h, r),
                     (0, hole+2*bevel, h+2*bevel, r+bevel)], steel, close=False)
    rim((0, y, 0), [(depth, hole, h, r), (bevel+.06, hole, h, r)], wall, close=False)
    box((depth+.1, y, 0), (.2, width, 6.3), black)


def smartphone():
    ti = material('Satin titanium', (.45, .414, .37), .315, .93, grain=.095)
    frame = material('Chamfer', (.67, .64, .59), .185, .96)
    pane = material('Aluminosilicate', (.009, .015, .026), .09, .26, .55)
    seal = material('Gasket', (.017, .019, .023), .48)
    antenna = material('Ceramic break', (.23, .2, .185), .37)
    liner = material('Oxide', (.044, .039, .035), .4, .7)
    faceplate(0, 11., 9.12, 3.28, 1.58, ti, .205, 6.83, liner)
    rim(ZERO, [(1., 9.08, 3.25, 1.59), (6.82, 9.08, 3.25, 1.59),
               (6.82, 8.71, 2.78, 1.37), (1., 8.71, 2.78, 1.37)], gun)
    barrel((3.95, 0, 0), (5.69, 6.5, .66), .28, black, b=.09)
    for j in range(12):
        for side in [-1, 1]:
            box((3.48, (j-5.5)*.5, side*.329), (3.78, .225, .045), gold, .021)
    for side in [-1, 1]:
        faceplate(side*7.04, 3.08, 1.74, 1.74, .87, ti, .08, .51, gun)
        screw((.16, side*7.04, 0), .815, rot=(0, -pi/2, 0), dark=True)
        count = 6 if side < 0 else 4
        for j in range(count):
            y = side*(9.68+2.2*j)
            faceplate(y, 2.2, 1.43, 1.43, .715, ti, .105, 1.23, liner)
            for k in range(-3, 4):
                length = (.68**2-(.18*k)**2)**.5
                pipe([(1.02, y+.18*k, -length), (1.02, y+.18*k, length)], .028, gun)
        end = 8.58+count*2.2
        for a, b, mat in [(end, 23., ti), (23., 24., antenna), (24., 28., ti)]:
            box((1.7, side*(a+b)/2, 0), (3.4, b-a, 6.3), mat)
        # Milled rounding from rail to cover glass.
        for a, b, mat in [(-28., -24., ti), (-24., -23., antenna), (-23., 23., ti),
                          (23., 24., antenna), (24., 28., ti)]:
            vs = [(1.-cos(t), u, side*(3.15+.76*sin(t))) for u in (a, b)
                  for t in np.linspace(0., pi/2, 16)]
            fs = [(i, i+1, i+17, i+16) for i in range(15)]
            geometry('Rounded rail', vs, fs if side == 1 else [f[::-1] for f in fs], mat, smooth=True)
        # Sweep the edge radius continuously around each plan-view corner.
        arc = np.linspace(0., pi/2, 17)
        section = [(5.+cos(t), -(3.15+.76*sin(t))) for t in arc[::-1]]
        section += [(5.+cos(t), 3.15+.76*sin(t)) for t in arc]
        turn = [(6.-r*cos(a), side*(28.+r*sin(a)), z)
                for a in np.linspace(0., pi/2, 33) for r, z in section]
        turn += [(147., side*(28.+r), z) for r, z in section]
        n = len(section)
        faces = [(i, i+1, i+1+n, i+n) for i in range(33*n) if i%n != n-1]
        geometry('Rolled corner', turn, faces if side > 0 else [f[::-1] for f in faces], ti, smooth=True)
        box((74., 0, side*3.52), (146., 66., .78), ti, .03, radius=5.)
        box((74., 0, side*3.94), (146.5, 66.46, .13), frame, .05, radius=5.)
    box((76., 0, 0), (138., 66., 6.4), seal, .13)
    box((75., 0, 4.015), (148., 66.36, .185), seal, .08, radius=5.)
    box((75., 0, 4.17), (147.65, 66.29, .38), pane, .17, radius=5.)
    box((75., 0, -4.07), (147.65, 66.29, .16), seal, .07, radius=5.)


def usbc():
    studio(.91, .82)
    felt = material('Graphite suede', (.058, .064, .073), .77, grain=.28)
    box((0, 0, -6.15), (420, 420, 4), felt)
    smartphone()
    plug = part('USB carriage')
    pearl = material('Natural anodized alloy', (.59, .615, .63), .29, .82, grain=.12)
    bright = material('Polished nickel', (.72, .69, .635), .188, .97, grain=.065)
    orange = material('Vermilion enamel', (.91, .135, .018), .26, .3, .33)
    rim(ZERO, [(-7., 8.38, 2.55, 1.268), (-.15, 8.38, 2.55, 1.268),
               (-.04, 8.35, 2.51, 1.24), (0., 8.27, 2.43, 1.2),
               (0., 7.99, 2.16, 1.07), (-.09, 7.92, 2.1, 1.04),
               (-7., 7.92, 2.1, 1.04)], bright, plug)
    rim(ZERO, [(-6.9, 7.94, 2.12, 1.05), (-.23, 7.94, 2.12, 1.05),
               (-.23, 6.92, 1.24, .61), (-6.9, 6.92, 1.24, .61)], black, plug)
    for side in [-1, 1]:
        for j in range(12):
            box((-2.81, (j-5.5)*.5, side*.604), (4.38, .24, .1), gold, .035, plug)
        for y in (-2.22, 2.22):
            box((-5.4, y, side*1.277), (.8, 1.04, .018), gun, .008, plug, radius=.2)
    barrel((-7.03, 0, 0), (.52, 10.87, 5.2), 2.56, rubber, plug, .14)
    barrel((-7.38, 0, 0), (.43, 11.21, 5.68), 2.8, bright, plug, .07)
    barrel((-12.84, 0, 0), (10.72, 11.38, 5.82), 2.86, pearl, plug, .26)
    barrel((-18.22, 0, 0), (.43, 11.16, 5.58), 2.75, bright, plug)
    barrel((-18.55, 0, 0), (.49, 10.82, 5.35), 2.65, orange, plug)
    barrel((-19.2, 0, 0), (1.1, 10.5, 5.21), 2.59, rubber, plug, .36)
    slide = guide(plug, -15.22, 5.67, orange, 3.94)
    deform = cord(True, black)
    # Flexible ribbed grommet follows the first three simulated elements.
    stations = np.linspace(0., 8., 101)
    phases = np.arange(48)*2*pi/48
    radius = 1.88+.59*(1.-stations/8.)-.146*(np.maximum(0., np.cos(stations*5.1))**3)
    sleeve = sweep_mesh(len(stations), 48, rubber)
    cyl((-19.81, 0, 0), 2.43, .79, rubber, plug, X, .17)
    def update(f, tip, lead, lock, motor):
        plug.location = at(tip)
        slide.location = at((motor[0, 0]-tip[0], 0., 0.))
        deform(lead)
        a, y, z = sample(lead, stations/2.5)
        sleeve(a[:, None]+radius[:, None, None]*(y[:, None]*np.cos(phases)[:, None]+z[:, None]*np.sin(phases)[:, None]))
        push = ease(f, 4, 74)
        reveal = ease(f, 85, 143)
        shot((-14.65+9.35*push-6.4*reveal, 0., .55), -.79+.24*push-.17*reveal,
             .55+.11*push+.19*reveal, 52.-20.*push+14.*reveal)
    return update


def router():
    case = material('Ceramic white ABS', (.735, .694, .606), .38, grain=.16)
    shell = material('Tin plated cage', (.59, .598, .58), .31, .88, grain=.11)
    th = material('Port insert', (.028, .042, .049), .415)
    amber = material('Amber lens', (.79, .238, .013), .22, .22, .55)
    green = material('Jade lens', (.023, .315, .137), .22, .26, .6)
    # Front cutout between two molded shell halves. A separate metal
    # shield wraps the upper and lower banks of each modular jack.
    box((45.2, 0, -9.22), (89, 169, 4.68), case, .82)
    box((45.2, 0, 10.98), (89, 169, 4.94), case, .72)
    box((46.1, 0, 13.44), (88.5, 168.6, .44), gun, .18)
    box((46.1, 0, 14.55), (89.2, 169, 2.1), case, .84)
    box((45, 0, -11.78), (78, 145, .6), rubber, .27)
    box((45, 0, .8), (60, 169, 16), th)
    for j in range(-20, 21):
        box((17, j*2.75, 15.602), (20, 1.23, .023), gun, .01, radius=.61)
        box((17, j*2.75+.13, 15.617), (19.8, .8, .022), black, .01, radius=.39)
    for k in range(-3, 4):
        jack = part('Eight position socket', (0, k*17.3, 0))
        box((7.51, 0, -5.24), (15, 16.95, 3.47), th, .18, jack)
        box((7.55, 0, 7.97), (15, 16.95, 1.2), th, .13, jack)
        box((13.62, 0, 1), (.8, 13, 10), black, .09, jack)
        for d in [-1, 1]:
            box((7.5, d*7.22, 1.55), (15, 2.47, 12.48), th, .11, jack)
            box((7.5, d*4.62, 5.44), (15, 2.83, 3.91), th, .085, jack)
            box((1.4, d*2.53, 5.77), (2.8, 1.34, 3.34), th, .08, jack)
            box((-.01, d*7.72, .96), (.23, 1.58, 14.83), shell, .07, jack)
            box((-.04, d*5.07, 6.85), (.31, 3.9, 2.83), shell, .09, jack)
            barrel((-.21, d*5.13, 6.87), (.27, 2.74, 1.68), .27, black, jack)
            barrel((-.275, d*5.13, 6.87), (.4, 2.33, 1.35), .22, green if d > 0 else amber, jack)
            box((.1, d*6.62, -.14), (.24, 1.04, 7.04), shell, .06, jack)
            box((-.13, d*7.93, -3.85), (.09, .48, 2.), gun, .042, jack)
            box((-.13, d*7.93, -3.48), (.125, .34, 1.12), steel, .055, jack)
            box((-.08, d*4.7, -5.79), (.36, 2.34, .38), gun, .09, jack)
        box((-.04, 0, -4.24), (.23, 15, 1.41), shell, .055, jack)
        box((-.06, 0, -6.47), (.21, 16.64, .76), shell, .065, jack)
        box((-.07, 0, 8.08), (.26, 16.74, .78), shell, .06, jack)
        for i in range(8):
            y = (i-3.5)*1.02
            pipe([(2.1, y, -3.51), (5.9, y, -3.29), (10.9, y, -3.08),
                  (11.48, y, -3.14), (12.6, y, -3.6)], .125, gold, jack)


def latch(plug, resin):
    # The central flexible tongue fits through the narrow roof slot.
    # Raised shoulders on either side actually pass behind the lip.
    pieces = []
    def strip(y0, y1, u, thickness, shoulder):
        n = len(u)
        fs = [(0, 1, 3, 2), (4*n-4, 4*n-2, 4*n-1, 4*n-3)]
        for j in range(n-1):
            for a, b in [(0, 2), (2, 3), (3, 1), (1, 0)]:
                fs.append(tuple(j*4+i for i in (a, b, b+4, a+4)))
        o = geometry('Snap tongue', np.zeros((4*n, 3)), fs, resin, parent=plug, b=.074)
        def change(q):
            vertices = []
            for s in u:
                top = 3.24+s*(3.88-1.93*q)/17.
                if shoulder:
                    top = max(3.22, 4.04+.2*s-q)
                for z in (top-thickness, top):
                    for y in (y0, y1):
                        vertices.append((-2.-s, y, z))
            o.data.vertices.foreach_set('co', (np.array(vertices, dtype='f')*S).ravel())
            o.data.update()
        pieces.append(change)
    strip(-1.58, 1.58, [0., 17.], .47, False)
    for d in [-1, 1]:
        strip(2.12*d-.81, 2.12*d+.81, [0., 1., 2., 3., 6.8], 1.12, True)
    pad = part('Thumb pad', parent=plug)
    box((.76, 0, -.23), (1.72, 3.42, .51), resin, .16, pad)
    for j in range(4):
        cyl((.18+.4*j, 0, .01), .09, 3.05, resin, pad, Y)
    def update(q):
        for change in pieces:
            change(q)
        pad.location = at((-19., 0, 7.12-1.93*q-.09))
        pad.rotation_euler.y = np.arctan((3.88-1.93*q)/17.)
    return update


def ethernet():
    studio(1.47, .74)
    box((0, 0, -14.1), (420, 420, 4), material('Slate bench', (.06, .098, .123), .59, grain=.37))
    router()
    clear = material('Polycarbonate', (.86, .953, .989), .084, glass=.91)
    resin = material('Molded tab', (.179, .347, .456), .215, .23, .54)
    resin.node_tree.nodes.get('Principled BSDF').inputs['Transmission Weight'].default_value = .21
    blue = material('Cobalt PVC', (.014, .135, .465), .34, grain=.18)
    jacket = material('Cable jacket', (.026, .2, .61), .39, grain=.15)
    yellow = material('Ochre polyurethane', (.995, .489, .026), .28, coat=.19)
    plug = part('Network carriage')
    # Clear four-wall body around the wire guide, including end comb.
    for d in [-1, 1]:
        box((-9.96, d*5.39, 0), (19.8, .8, 6.34), clear, .27, plug)
        box((-10.65, 0, 2.54*d), (18.6, 10.46, 1.24), clear, .19, plug)
        box((-11.64, d*5.77, -.68), (11.5, .15, .32), clear, .06, plug)
        box((-10., d*5.41, 3.133), (18.63, .38, .19), clear, .086, plug)
    box((-1.01, 0, .63), (2.02, 10.38, 5.11), clear, .22, plug)
    box((-17.52, 0, 2.84), (2.63, 8.9, .77), clear, .24, plug)
    box((-2.82, 0, 3.04), (2.4, 5.99, .48), resin, .15, plug)
    colors = [(.963, .808, .59), (.99, .183, .012), (.72, .933, .72), (.019, .188, .72),
              (.589, .797, .964), (.01, .465, .124), (.958, .844, .734), (.265, .069, .02)]
    for i, c in enumerate(colors):
        m = material('Insulator', c, .29, coat=.26)
        y = (i-3.5)*1.02
        pipe([(-20.3, y*.52, .61*(-1)**i), (-17.8, y*.63, .47*(-1)**i),
              (-15.2, y*1.04, .54), (-13., y*1.153, .68), (-8.42, y*1.14, .68),
              (-4.6, y, .54), (-2.3, y, .31)], .489, m, plug)
        box((-1.21, y, 1.12), (1.53, .53, 3.46), gold, .089, plug)
        box((-.86, y, 2.867), (1.31, .552, .238), gold, .08, plug)
        box((-2.18, y, -1.68), (3.85, .55, 2.96), gold, .12, plug)
        box((-2.79, y, .17), (1.38, .46, 1.26), gold, .09, plug)
        box((-1.1, y, -2.97), (2.02, .61, .43), gold, .08, plug)
        box((-1.52, y+.51, 0.), (2.89, .17, 6.27), clear, .074, plug)
    barrel((-22.7, 0, -.11), (6.62, 12.09, 7.04), 2.23, blue, plug, .51)
    barrel((-20.44, 0, -.11), (.74, 12.33, 7.25), 2.27, jacket, plug, .24)
    barrel((-27.62, 0, 0), (5.43, 7.45, 6.31), 3.12, blue, plug, .39)
    for j in range(5):
        barrel((-26.42-.87*j, 0, 0), (.58, 10.39-.79*j, 7.07-.15*j), 3.16, blue, plug, .21)
    slide = guide(plug, -23.71, 6., yellow, 4.85)
    flex = latch(plug, resin)
    shoe = part('Pneumatic press', parent=plug)
    box((0, 0, .465), (2.56, 3.19, .93), yellow, .26, shoe)
    cyl((0, 0, 4.14), 1.04, 6.74, steel, shoe, b=.13)
    cyl((0, 0, 7.48), 1.58, 2.1, gun, shoe, b=.18)
    box((0, 31, 8.96), (3.68, 66, 2.33), gun, .49, shoe)
    screw((0, 0, 10.13), 1.1, shoe)
    box((0, 25, 10.126), (1.04, 46, .06), yellow, .025, shoe)
    deform = cord(False, jacket)
    def update(f, tip, lead, lock, motor):
        plug.location = at(tip)
        slide.location = at((motor[0, 0]-tip[0], 0., 0.))
        flex(lock[0])
        shoe.location = at((-18.45, 0, motor[2, 0]))
        deform(lead)
        close = ease(f, 3, 67)-ease(f, 98, 143)
        shot((-14.8+10.9*close, .1, 1.75+1.29*close), -.42+.09*close-.133*sin(f*pi/143.),
             .94-.56*close+.078*ease(f, 97, 143), 64.-23.*close, 11.)
    return update


def motherboard():
    mask = material('Petrol soldermask', (.008, .073, .079), .305, .28, .26, .105)
    track = material('Masked copper', (.017, .103, .106), .29, .4, .35)
    pad = material('ENIG', (.68, .396, .102), .328, .85)
    solder = material('Reflow solder', (.41, .439, .472), .281, .87, grain=.13)
    epoxy = material('IC encapsulant', (.016, .022, .026), .52, grain=.093)
    ceramic = material('X7R', (.375, .219, .109), .412, .19)
    ink = material('Silkscreen', (.644, .68, .59), .5)
    box((10, 0, -1.18), (180, 156, 1.06), mask)
    for d in [-1, 1]:
        for i in range(17):
            y = d*(.25+i*.5)
            x = 5.25+.36*(i%5)
            k = d*(2.+2.5*(i%4 == 0))
            pipe([(4.1, y, -.659), (x, y, -.659), (x+abs(k), y+k, -.659),
                  (17.4, y+k, -.659)], .068, track)
        for j in range(13):
            y = d*(8.14+j*.255)
            x = -6.4+.294*j
            pipe([(-32, y, -.649), (x, y, -.649), (x+3, y+3*d, -.649),
                  (8, y+3*d, -.649)], .054, track)
        for i in range(21):
            x = -18+i*1.25
            y = d*(7.61 if i%2 else 7.14)
            cyl((x, y, -.646), .18, .012, track, n=16)
            cyl((x, y, -.63), .084, .017, black, n=16)
    def smd(x, y, a, size, m):
        group = part('Passive', (x, y, -.644), rot=(0, 0, a))
        box((0, 0, .28*size), (1.17*size, .8*size, .54*size), m, .065*size, group)
        for s in [-1, 1]:
            box((.64*s*size, 0, .079*size), (.67*size, .94*size, .19*size), solder, .087*size, group)
            box((.61*s*size, 0, .312*size), (.355*size, .839*size, .59*size), steel, .07*size, group)
    for a, b, count, orientation in [(-13., -9.9, 6, 0), (7.8, -4.65, 7, 1),
                                      (-15., 9.8, 8, 0), (2.8, 9.43, 5, 0),
                                      (-9., 12., 5, 0), (5., -11.2, 4, 0)]:
        for j in range(count):
            x = a+(1-orientation)*j*1.48
            y = b+orientation*j*1.48
            smd(x, y, (1-orientation)*pi/2, rng.choice([.65, .86, 1.]), ceramic if j%3 else black)
    for a, b, w, h in [(15.5, -.1, 11, 13), (-2.2, -13.9, 7, 7),
                        (-22., 11.7, 8., 9.), (-13.3, -16.5, 10., 7.),
                        (12., 14., 8., 8.), (-1.6, 17.2, 9., 6.5)]:
        box((a, b, -.03), (w, h, 1.09), epoxy, .16, radius=.36)
        cyl((a-w/2+.85, b-h/2+.85, .526), .29, .026, gun, b=.01)
        for s in [-1, 1]:
            for j in range(int(h/.61)-2):
                y = b-h/2+1.+.61*j
                box((a+s*(w/2+.27), y, -.48), (.92, .285, .31), solder, .07)
            box((a, b+s*(h/2+.29), -.624), (w+.38, .104, .036), ink)
    for x, y in [(-3., 9.8), (11., -11.), (-18.2, -9.5)]:
        cyl((x, y, -.579), 2.11, .141, pad, b=.044)
        cyl((x, y, -.32), 1.7, .4, steel, b=.11)
        screw((x, y, -.11), 1.51, dark=True)
    for j in range(14):
        cyl((4.83+.74*(j%2), -4.66+.71*j, -.625), .208, .05, pad, n=24)
        cyl((4.83+.74*(j%2), -4.66+.71*j, -.598), .092, .011, black, n=16)


def zif():
    ivory = material('Glass filled LCP', (.812, .755, .593), .338, grain=.083)
    clamp = material('Locking comb', (.021, .026, .034), .33, grain=.063)
    bronze = material('Beryllium copper', (.686, .371, .119), .247, .89)
    box((2.13, 0, -.415), (4.34, 13.16, .46), ivory, .09)
    box((3.995, 0, .145), (.77, 12.3, 1.22), ivory, .13)
    pivot = (3.46, 0, .6)
    hinge = part('Over center lock', pivot)
    for side in [-1, 1]:
        box((2.08, side*6.02, .035), (4.27, 1.68, 1.349), ivory, .138)
        box((2.98, side*6.25, .692), (2.49, 1.156, .66), ivory, .139)
        box((1.56, side*6.693, -.477), (2.88, .926, .309), steel, .077)
        box((.483, side*6.27, .166), (.418, 1.01, 1.25), steel, .086)
        cyl((3.46, side*5.876, .6), .385, 2.19, bronze, rot=Y, b=.073)
        cyl((3.46, side*6.951, .6), .274, .085, gun, rot=Y, b=.027)
    for i in range(20):
        y = (i-9.5)*.5
        box((2.39, y, -.169), (2.109, .224, .113), gold, .05)
        box((4.079, y, -.36), (1.24, .293, .494), bronze, .075)
        box((4.074, y, .715), (.52, .246, .158), bronze, .038)
        box((-1.37, y, -.374), (1.96, .275, .196), bronze, .067, hinge)
    box((-1.556, 0, .016), (3.74, 10.26, .714), clamp, .137, hinge)
    cyl(ZERO, .431, 10.46, clamp, hinge, Y, .065)
    box((-3.05, 0, .329), (.647, 10.086, .449), clamp, .091, hinge)
    for j in range(19):
        box((-1.36, (j-9)*.5, .377), (1.96, .172, .057), gun, .025, hinge)
    fork = part('Closure roller', pivot)
    cyl((-2.119, 0, 1.185), .794, 8.53, rubber, fork, Y, .149)
    cyl((-2.119, 20, 1.185), .472, 49.54, steel, fork, Y, .069)
    cyl((-2.119, 7.99, 1.185), .704, 1.32, gold, fork, Y, .115)
    box((-2.119, 37, 1.185), (2.28, 57, 2.21), gun, .31, fork)
    return hinge, fork


def ribbon():
    studio(.782, .68)
    motherboard()
    hinge, fork = zif()
    pi_film = material('Honey polyimide', (.303, .062, .005), .29, .19, .35, .091)
    copper = material('Laminated copper', (.891, .379, .062), .255, .71, .39)
    stiffener = material('Blue backing', (.009, .186, .457), .302, .26, .21, .116)
    plug = part('Stiffened end')
    box((-4.99, 0, -.016), (10.02, 10., .171), pi_film, .036, plug, radius=.334)
    box((-6.48, 0, -.106), (7.04, 9.97, .052), stiffener, .022, plug, radius=.182)
    box((-5.32, 0, .08), (4.07, 9.97, .053), stiffener, .022, plug, radius=.122)
    for j in range(20):
        y = (j-9.5)*.5
        box((-1.631, y, .081), (2.981, .302, .05), gold, .015, plug, radius=.086)
        box((-1.631, y, -.109), (2.981, .302, .026), gold, .011, plug, radius=.086)
        box((-8.66, y, .069), (2.68, .29, .03), copper, .012, plug)
    # Vacuum pickup on a pair of captive bellows.
    for s in [-1, 1]:
        for j in range(3):
            cyl((-7.56, s*2.99, .327+.338*j), 1.449-.083*j, .44, rubber, plug, b=.146)
        cyl((-7.56, s*2.99, 1.232), .876, .654, steel, plug, b=.092)
    box((-7.56, 0, 1.902), (3.3, 9.74, 1.05), gun, .321, plug)
    for s in [-1, 1]:
        screw((-7.56, s*3.12, 2.439), .717, plug)
    cyl((-7.56, 0, 3.262), 1.27, 1.91, steel, plug, b=.167)
    cyl((-7.56, 0, 4.044), 1.606, .459, gold, plug, b=.092)
    slide = part('Vacuum slide', parent=plug)
    box((-7.56, 24, 4.786), (4.35, 52, 1.56), gun, .344, slide)
    box((-7.56, 0., 5.567), (3.51, 1.13, .094), black, .041, slide, radius=.54)
    cyl((-7.56, 0., 5.649), .445, .146, steel, plug, b=.062)
    box((-7.56, 24, 5.564), (.93, 46, .069), stiffener, .034, slide)
    u = np.linspace(0., 24., 169)
    film = sweep_mesh(len(u), 4, pi_film, False)
    traces = [sweep_mesh(len(u), 4, copper, False) for _ in range(20)]
    def update(f, tip, lead, lock, motor):
        plug.location = at(tip)
        slide.location = at((motor[0, 0]-tip[0], 0., 0.))
        hinge.rotation_euler.y = lock[0]
        fork.rotation_euler.y = motor[2, 0]
        a, y, z = sample(lead, u)
        def sheet(writer, center, half, lo, hi):
            writer(a[:, None]+y[:, None]*np.array([center+half, center-half, center-half, center+half])[:, None]+
                   z[:, None]*np.array([hi, hi, lo, lo])[:, None])
        sheet(film, 0., 5., -.1, .057)
        for j, trace in enumerate(traces):
            sheet(trace, (j-9.5)*.5, .145, .048, .084)
        close = ease(f, 5, 87)
        wide = ease(f, 108, 143)
        shot((-8.86+7.72*close-7.38*wide, 0., .6+1.17*wide),
             -.54+.25*close-.25*wide, 1.01-.37*close+.058*wide,
             37.-12.*close+13.*wide, 13.)
    return update


def setup(width, samples):
    global camera, steel, gun, black, rubber, gold
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'OPTIX'
    pref.get_devices()
    devices = []
    for device in pref.devices:
        device.use = device.type == 'OPTIX'
        if device.use:
            devices.append(device.name)
    if not devices:
        raise RuntimeError('OptiX device required')
    cycles = scene.cycles
    cycles.device = 'GPU'
    cycles.samples = samples
    cycles.use_denoising = True
    cycles.denoiser = 'OPTIX'
    cycles.seed = 42
    cycles.max_bounces = 5
    cycles.diffuse_bounces = 2
    cycles.glossy_bounces = 3
    cycles.transmission_bounces = 5
    cycles.transparent_max_bounces = 18
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.sample_clamp_indirect = 4.
    cycles.adaptive_threshold = .033
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = width
    settings = scene.render.image_settings
    settings.file_format = 'PNG'
    settings.color_mode = 'RGB'
    settings.color_depth = '8'
    settings.compression = 10
    scene.render.fps = 24
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.world = bpy.data.worlds.new('Neutral tent')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (.51, .59, .72, 1.)
    bg.inputs['Strength'].default_value = .38
    camera = part('Macro', data=bpy.data.cameras.new('Macro lens'))
    scene.camera = camera
    camera.data.lens = 71
    camera.data.sensor_width = 36
    camera.data.clip_start = .008
    camera.data.dof.use_dof = True
    steel = material('Stainless', (.544, .571, .617), .244, .94, grain=.117)
    gun = material('Gunmetal', (.062, .082, .112), .301, .83, grain=.092)
    black = material('Carbon', (.008, .011, .014), .376)
    rubber = material('Elastomer', (.027, .03, .036), .451, grain=.152)
    gold = material('Gold plate', (.981, .568, .139), .218, .94)
    return scene, devices


def main():
    name, dest, start, end, size, spp = sys.argv[sys.argv.index('--')+1:]
    out = Path(dest)
    frames = out/'frames'
    frames.mkdir(exist_ok=True)
    stills = os.getenv('STILLS', '').strip()
    indices = [int(i) for i in stills.split(',') if i.strip()] if stills else range(int(start), int(end))
    if not indices or min(indices) < 0 or max(indices) > 143:
        raise ValueError('Expected global indices in 0..143')
    with np.load(out/'state.npz', allow_pickle=False) as data:
        states = [data[key] for key in ('tip', 'lead', 'lock', 'motor')]
    assert all(len(a) == 144 and np.isfinite(a).all() for a in states)
    scene, devices = setup(int(size), int(spp))
    update = {'usbc': usbc, 'ethernet': ethernet, 'ribbon': ribbon}[name]()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta = dict(scene=name, engine='Cycles', device='OPTIX', devices=devices,
                blender=bpy.app.version_string, denoiser='OPTIX', seed=42,
                width=int(size), resolution=[int(size), int(size)], samples=int(spp),
                render_sha256=sha, sha256=sha)
    (out/'render_meta.json').write_text(json.dumps(meta, indent=2)+'\n')
    for f in indices:
        update(f, *(a[f] for a in states))
        bpy.context.view_layer.update()
        scene.render.filepath = str(frames/f'{f:04d}.png')
        bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()

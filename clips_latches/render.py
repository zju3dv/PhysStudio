"""Headless Cycles product photography of the cached CUDA trajectories."""
import hashlib
import json
import os
from pathlib import Path
import sys
from math import pi, sin, cos, radians
import numpy as np
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
name, root, start, end, width, samples = sys.argv[sys.argv.index('--')+1:]
out = Path(root)
data = np.load(out/'state.npz', allow_pickle=False)
states = data['states']
assert str(data['scene']) == name and len(states) == 144 and np.isfinite(states).all()
frames = out/'frames'
frames.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == 'OPTIX'
assert any(d.use for d in prefs.devices)
cy = sc.cycles
cy.device = 'GPU'
cy.samples = int(samples)
cy.use_denoising = True
cy.denoiser = 'OPTIX'
cy.max_bounces = 4
cy.diffuse_bounces = 2
cy.glossy_bounces = 3
cy.use_adaptive_sampling = True
cy.adaptive_threshold = .045
sc.render.use_persistent_data = True
sc.render.resolution_x = sc.render.resolution_y = int(width)
sc.render.resolution_percentage = 100
sc.render.fps = 24
im = sc.render.image_settings
im.file_format, im.color_mode, im.color_depth, im.compression = 'PNG', 'RGB', '8', 10
sc.view_settings.view_transform = 'AgX'
sc.view_settings.look = 'AgX - Medium High Contrast'
sc.world = bpy.data.worlds.new('Ambient')
sc.world.use_nodes = True
sc.world.node_tree.nodes.get('Background').inputs[0].default_value = (.31,.34,.40,1)
S = .01  # millimetre CAD coordinates in a uniformly magnified macro set
Z, Y, X = (0,0,1), (0,1,0), (1,0,0)


def node(label, data=None, parent=None, p=(0,0,0)):
    obj = bpy.data.objects.new(label,data)
    sc.collection.objects.link(obj)
    obj.parent = parent
    obj.location = p
    return obj


stage = node('Macro set')
stage.scale = (S,)*3


def shoot(center, direction, span, fstop, key, focus=None, lens=78):
    target = Vector(center)*S
    dist = span*S*lens/36
    cam = node('Macro prime',bpy.data.cameras.new('Macro'))
    cam.location = target + Vector(direction).normalized()*dist
    cam.rotation_euler = (target-cam.location).to_track_quat('-Z','Y').to_euler()
    sc.camera = cam
    cam.data.lens = lens
    cam.data.clip_start = .004
    dof = cam.data.dof
    dof.use_dof = True
    dof.aperture_fstop = fstop
    dof.aperture_blades = 9
    dof.focus_distance = dist if focus is None else (cam.location-Vector(focus)*S).dot(Vector(direction).normalized())
    def light(loc, wh, power, color):
        lamp = bpy.data.lights.new('Diffusion frame','AREA')
        o = node('Soft box',lamp)
        o.location = target + Vector(loc)*span*S
        o.rotation_euler = (target-o.location).to_track_quat('-Z','Y').to_euler()
        lamp.color = color
        lamp.shape = 'RECTANGLE'
        lamp.size, lamp.size_y = [i*span*S for i in wh]
        lamp.energy = power*(span*S)**2
    light(key,(1.15,1.62),68,(1,.87,.74))
    light((.83,.96,1.13),(.28,1.7),39,(.76,.87,1))
    light((-1.15,.63,.58),(.21,1.36),15,(1,.81,.57))
    light((1.08,-1.2,.45),(.86,1.14),13,(.78,.87,1))


def mat(label, color, rough=.41, metal=0., grain=.15, scale=(6,6,6), weave=0., coat=0.):
    m = bpy.data.materials.new(label)
    m.use_nodes = True
    tree = m.node_tree
    add, link = tree.nodes.new, tree.links.new
    bs = tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*color,1)
    bs.inputs['Roughness'].default_value = rough
    bs.inputs['Metallic'].default_value = metal
    bs.inputs['Coat Weight'].default_value = coat
    if not grain:
        return m
    coord = add('ShaderNodeTexCoord').outputs['Object']
    def mult(vec, factors):
        n = add('ShaderNodeVectorMath')
        n.operation = 'MULTIPLY'
        n.inputs[1].default_value = factors
        link(vec,n.inputs[0])
        return n.outputs[0]
    def mathop(op,a,b=0.):
        n = add('ShaderNodeMath')
        n.operation = op
        link(a,n.inputs[0])
        if isinstance(b,(float,int)):
            n.inputs[1].default_value = b
        else:
            link(b,n.inputs[1])
        return n.outputs[0]
    noise = add('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 1.
    noise.inputs['Detail'].default_value = 3.
    noise.inputs['Roughness'].default_value = .63
    link(mult(coord,scale),noise.inputs[0])
    height = noise.outputs[0]
    if weave:
        sep = add('ShaderNodeSeparateXYZ')
        link(mult(coord,(2*pi/weave,2*pi/weave,2*pi/weave)),sep.inputs[0])
        ax, ay, az = [mathop('SINE',t) for t in sep.outputs]
        warp = mathop('MULTIPLY',ax,ay)
        ridges = mathop('ADD',mathop('MULTIPLY',ay,ay),warp)
        height = mathop('ADD',height,mathop('MULTIPLY',ridges,.23))
        bs.inputs['Sheen Weight'].default_value = .21
    bump = add('ShaderNodeBump')
    bump.inputs['Strength'].default_value = min(grain*1.32,.85)
    bump.inputs['Distance'].default_value = (.14 if weave else .041)*S
    link(height,bump.inputs['Height'])
    link(bump.outputs[0],bs.inputs['Normal'])
    ramp = add('ShaderNodeValToRGB')
    for e, k, pos in zip(ramp.color_ramp.elements,(1-grain,1+grain),(.23,.79)):
        e.position = pos
        e.color = (*[c*k for c in color],1)
    link(height,ramp.inputs[0])
    link(ramp.outputs[0],bs.inputs['Base Color'])
    link(mathop('ADD',mathop('MULTIPLY',noise.outputs[0],.21),rough-.105),bs.inputs['Roughness'])
    return m


def mesh(label, verts, faces, material, parent=stage, bevel=0, smooth=False):
    me = bpy.data.meshes.new(label)
    me.from_pydata(verts,[],faces)
    me.materials.append(material)
    me.update()
    obj = node(label,me,parent)
    if smooth or bevel:
        for poly in me.polygons:
            poly.use_smooth=True
    if bevel:
        b = obj.modifiers.new('Tool radius','BEVEL')
        b.width = bevel
        b.segments = 4
        b.angle_limit = .43
        b.harden_normals = True
        b.use_clamp_overlap = True
        w = obj.modifiers.new('Plane normals','WEIGHTED_NORMAL')
        w.keep_sharp = True
    return obj


def prism(points, lo, hi, material, bevel=.1, parent=stage, axis='z', label='Moulding'):
    # Orient the caps outwards even for mirrored sections.
    i,j = {'z':(0,1),'y':(0,2),'x':(1,2)}[axis]
    k = 3-i-j
    n = len(points)
    v = np.zeros((2*n,3))
    v[:,[i,j]] = np.tile(points,(2,1))
    v[:n,k],v[n:,k] = lo,hi
    faces = [list(reversed(range(n))),list(range(n,2*n))]
    faces += [(a,(a+1)%n,(a+1)%n+n,a+n) for a in range(n)]
    area = sum(x*y1-y*x1 for (x,y),(x1,y1) in zip(points,points[1:]+points[:1]))
    if (area < 0) != (axis=='y'):
        faces = [tuple(reversed(f)) for f in faces]
    return mesh(label,v.tolist(),faces,material,parent,bevel)


def box(p, size, material, b=.12, parent=stage):
    x,y,z = [d*.5 for d in size]
    ob = prism([(-x,-y),(x,-y),(x,y),(-x,y)],-z,z,material,b,parent)
    ob.location = p
    return ob


def cyl(p,r,length,material,b=.04,parent=stage,axis=Z,n=48):
    ob = prism([(r*cos(2*pi*i/n),r*sin(2*pi*i/n)) for i in range(n)],
               -length/2,length/2,material,b,parent,label='Turning')
    ob.location = p
    ob.rotation_euler = Vector(axis).to_track_quat('Z','Y').to_euler()
    return ob


def lathe(p, profile, material, parent=stage, axis=Z, n=64, b=.04):
    # Closed section (radius, axial station), outside first, ascending.
    v = [(r*cos(2*pi*i/n),r*sin(2*pi*i/n),z) for r,z in profile for i in range(n)]
    f = [(j*n+i,j*n+(i+1)%n,((j+1)*n+(i+1)%n)%len(v),((j+1)*n+i)%len(v))
         for j in range(len(profile)) for i in range(n)]
    ob = mesh('Turned sleeve',v,f,material,parent,b,True)
    ob.location = p
    ob.rotation_euler = Vector(axis).to_track_quat('Z','Y').to_euler()
    return ob


def line(points,r,material,parent=stage,cyclic=False):
    cu = bpy.data.curves.new('Cord','CURVE')
    cu.dimensions='3D'
    cu.bevel_depth = r
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    spl = cu.splines.new('POLY')
    spl.points.add(len(points)-1)
    spl.points.foreach_set('co',np.array([(*p,1.) for p in points],dtype='f').ravel())
    spl.use_cyclic_u = cyclic
    cu.materials.append(material)
    return node('Cord',cu,parent)


def flex(obj,axis,shift,base,tip,sign=1.):
    # Fixed-guided cubic mode, matched to the rigid translating contact pad.
    v = np.array([tuple(a.co) for a in obj.data.vertices])
    t = np.clip((v[:,axis]-base)/(tip-base),0.,1.)
    w = t*t*(3-2*t)*sign
    def bend(delta):
        pts = v.copy()
        pts[:,shift] += w*delta
        obj.data.vertices.foreach_set('co',pts.astype('f').ravel())
        obj.data.update()
    return bend


rubber = mat('Vulcanized rubber',(.014,.017,.021),.57,grain=.28)
black = mat('Black oxide',(.034,.044,.055),.29,.72,.13)
alloy = mat('Satin aluminium',(.47,.53,.58),.31,.89,.22,(1,1,40))
chrome = mat('Nickel',(.60,.64,.66),.18,.93,.10)
brass = mat('Anodized champagne',(.64,.35,.105),.3,.77,.12)


def braided_lead():
    """Interlaced flattened yarns swept along the guided Hermite spans."""
    colors = [(.80,.158,.025),(.93,.253,.042),(.47,.060,.014),(.95,.74,.35)]
    dyes = [mat('Dyed multifilament',c,.54,grain=.23,scale=(22,22,22)) for c in colors]
    count, n, m = 20, 741, 6
    stations = np.linspace(-44,44,n)[None,:,None]
    phase = np.arange(2*count)[:,None,None]
    theta = 2*pi*(phase/count+stations/22*np.where(phase<count,1,-1))
    cross = np.arange(m)[None,None,:]*2*pi/m
    radius = 3.013 + .076*np.cos(2*pi*count*stations/22)*np.where(phase<count,1,-1) + .073*np.cos(cross)
    x = radius*np.cos(theta)-.49*np.sin(cross)*np.sin(theta)
    z = radius*np.sin(theta)+.49*np.sin(cross)*np.cos(theta)
    y = np.broadcast_to(stations,x.shape)
    idx = np.arange(x.size).reshape(x.shape)[:,:-1,:]
    nx = np.roll(idx,-1,axis=2)
    faces = np.stack([idx,idx+m,nx+m,nx],axis=-1).reshape(-1,4)
    obj = mesh('Braided jacket',np.stack([x,y,z],axis=-1).reshape(-1,3).tolist(),
               faces.tolist(),dyes[0],smooth=True)
    for d in dyes[1:]:
        obj.data.materials.append(d)
    ids = [3 if i%10==2 else 2 if i%5==1 else i%2 for i in range(2*count)]
    obj.data.polygons.foreach_set('material_index',np.repeat(ids,(n-1)*m).astype('i'))
    core = line([(0,float(a),0) for a in stations.ravel()],2.94,dyes[2])
    t = np.clip((abs(stations)-4.48)/10.52,0.,1.)
    def update(center,drive):
        h = center+(drive-center)*t*t*(3-2*t)
        slope = (drive-center)*np.sign(stations)*6*t*(1-t)/10.52
        norm = np.sqrt(1+slope*slope)
        xyz = np.stack([x,y-z*slope/norm,h+z/norm],axis=-1)
        obj.data.vertices.foreach_set('co',xyz.astype('f').ravel())
        obj.data.update()
        pts = np.stack([np.zeros_like(h),stations,h,np.ones_like(h)],axis=-1)
        core.data.splines[0].points.foreach_set('co',pts.astype('f').ravel())
        core.data.update_tag()
    return update


def cableclip():
    shoot((0,0,7.8),(.76,-1,.60),34,7.1,(-.68,-.93,1.30),focus=(0,-2,8))
    oak = mat('Oiled white oak',(.42,.222,.101),.46,grain=.54,scale=(.065,1.84,2))
    desk = box((0,0,-8),(350,350,16),oak,.9)
    desk.rotation_euler.z = .14
    keys = mat('Porcelain keycaps',(.72,.71,.64),.44)
    keyboard = node('Keyboard',parent=stage,p=(-49,18,0))
    keyboard.rotation_euler.z = -.22
    box((-36,0,2.5),(109,100,5),alloy,2,keyboard)
    box((-36,0,5),(106,97,1.1),rubber,.44,keyboard)
    for a in range(4):
        for i in range(5):
            box((8-19*a,19*(i-2),7.4),(17.8,17.8,5.8),keys,1.52,keyboard)
    teal = mat('Petrol TPU',(.025,.154,.175),.39,grain=.23,scale=(9,9,9),coat=.09)
    pad = mat('Dark elastomer',(.016,.049,.060),.57,grain=.23)
    box((0,0,.36),(13.4,10.6,.72),rubber,.27)
    box((0,0,1.53),(14.1,11,1.74),teal,.69)
    box((0,0,2.35),(5.8,9.35,.10),pad,.04)
    for i in range(-3,4):
        box((0,i*1.26,2.407),(4.9,.34,.06),rubber,.03)
    jaws, clamps = [], []
    for side in (-1,1):
        # End of each cantilever is a circular hook in transverse section.
        wall = [(3.40+.12*(1-i/12)**2,2.05+6.38*i/12) for i in range(13)]
        wall += [(2.37,8.65)]
        wall += [(2.37+1.15*cos(-pi/2-pi*i/24),9.8+1.15*sin(-pi/2-pi*i/24)) for i in range(1,25)]
        wall += [(3.80,10.95),(4.44,10.77),(4.97,10.15),(5.06,9.52)]
        wall += [(5.06+.68*(i/12)**3,8.55-6.5*i/12) for i in range(13)]
        ob = prism([(side*x,z) for x,z in wall],-4.45,4.45,teal,.34,axis='y')
        jaws.append(flex(ob,2,0,2.2,8.45,side))
        for i in range(3):
            box((side*(5.72+i*.29),0,2.36),(.13,7.7-i*.6,.14),pad,.06)
        clamp = node('Cable saddle',parent=stage,p=(0,16.65*side,0))
        clamps.append(clamp)
        lathe((0,0,0),[(3.54,-1.67),(3.54,1.67),(3.12,1.67),(3.12,-1.67)],rubber,clamp,Y)
        lathe((0,0,0),[(4.05,-1.46),(4.30,-1.2),(4.30,1.2),(4.05,1.46),
                         (3.51,1.46),(3.51,-1.46)],black,clamp,Y)
        for i in (-1,1):
            lathe((0,.97*i,0),[(4.33,-.073),(4.33,.073),(4.24,.073),(4.24,-.073)],brass,clamp,Y)
        cyl((0,0,4.43),1.35,1.49,black,.16,clamp)
        cyl((0,0,5.14),1.44,.58,alloy,.09,clamp)
        cyl((0,0,19.4),.96,28.4,chrome,.07,clamp)
    lead = braided_lead()
    def update(row):
        u,qa,qb,d = row[:4]
        lead(u,d)
        for bend,q,grip in zip(jaws,[qa,qb],clamps):
            bend(q)
            grip.location.z = d
    return update


def stitch(a,b,step,r,material,parent=stage):
    a,b = Vector(a),Vector(b)
    count = max(1,round((b-a).length/step))
    d = (b-a)/count
    for j in range(count):
        p = a+j*d
        line([p+Vector((0,0,-r)),p+.17*d,p+.69*d,p+.86*d+Vector((0,0,-r))],r,material,parent)


def backpack():
    shell = mat('Washed ripstop',(.126,.153,.092),.74,grain=.46,scale=(4,5,6),weave=.44)
    seam = mat('Bound piping',(.048,.068,.045),.68,grain=.42,weave=.39)
    thread = mat('Waxed thread',(.41,.33,.17),.63)
    box((0,0,-6),(340,240,12),shell,4)
    pack = node('Zipped pocket',parent=stage,p=(0,30,0))
    pack.rotation_euler.z = -.13
    box((0,41,.21),(200,74,4.74),shell,2.28,pack)
    box((0,-2,.38),(200,13,1.4),seam,.45,pack)
    for side in (-1,1):
        y = side*2.25
        line([(-96,y,1.29),(96,y,1.29)],.56,seam,pack)
        for i in range(-36,32):
            box((i*2+side*.50,side*.98,1.42),(1.33,2.71,1.9),black,.53,pack)
    for y,z in [(7,2.61),(-6,1.09)]:
        stitch((-64,y,z),(60,y,z),3.7,.105,thread,pack)
    line([(-90,-26,0),(0,-23,1),(100,-31,0)],1.6,seam)
    stitch((-76,-28,.12),(-2,-25,.12),3,.12,thread)
    for k in range(11):
        line([(-85,8*k-70,.02),(85,8*k-70,.02)],.049,seam)
        line([(8*k-42,-70,.02),(8*k-42,70,.02)],.049,seam)


def buckle():
    shoot((-9,0,4),(-.29,-.6,1),77,4.7,(-.9,-.63,1.4),focus=(-4,-2,6))
    backpack()
    resin = mat('Anthracite acetal',(.036,.052,.066),.345,grain=.21,scale=(8,8,8),coat=.12)
    orange = mat('Vermilion nylon',(.73,.103,.019),.364,grain=.18,coat=.15)
    accent = mat('Moulded grooves',(.33,.039,.008),.46)
    web = mat('Olive herringbone',(.146,.144,.082),.67,grain=.48,scale=(4,7,4),weave=.53)
    selvedge = mat('Selvedge',(.061,.069,.042),.62,grain=.33,weave=.47)
    flax = mat('Flax',(.53,.38,.20),.63,grain=.32)
    male = node('Guided plug',parent=stage)

    def anchor(x,sign,parent,plastic):
        # Folded, stitched tape around a real cross-pin. Rigid with its end.
        for side in (-1,1):
            box((x-sign*4.25,side*11.55,5.5),(12,3.42,7.84),plastic,1.04,parent)
            cyl((x,side*13.24,5.5),1.67,.23,black,.08,parent,Y)
            cyl((x,side*13.38,5.5),.79,.11,alloy,.045,parent,Y)
        cyl((x,0,5.5),2.27,20.8,plastic,.25,parent,Y)
        section = [(x+sign*61,9.03)]
        section += [(x-sign*3.53*sin(a),5.5+3.53*cos(a)) for a in np.linspace(0,pi,25)]
        # Run the folded tail back against the underside of the stitched tape.
        fold = [(x+sign*t,1.97+4.59*(t/7)**2*(3-2*t/7)) for t in np.linspace(.35,7,20)]
        section += fold+[(x+sign*28,6.56),(x+sign*28,7.78)]
        section += [(xx,zz+1.22) for xx,zz in reversed(fold)]
        section += [(x-sign*2.31*sin(a),5.5+2.31*cos(a)) for a in np.linspace(pi,0,25)]
        section += [(x+sign*61,7.81)]
        prism(section,-9.38,9.38,web,.15,parent,'y')
        for side in (-1,1):
            for j in range(4):
                line([(x,side*(9.16-j*.24),9.03),(x+sign*61,side*(9.16-j*.24),9.03)],.109,selvedge,parent)
            stitch((x+sign*1,side*7.6,9.07),(x+sign*55,side*7.6,9.07),2.55,.086,flax,parent)
        for i in range(12):
            xx = x+sign*(8+i*.175)
            line([(xx,-7.31,9.06),(xx+.09,7.31,9.06)],.115,selvedge,parent)
    anchor(23,1,stage,resin)
    anchor(-24,-1,male,orange)
    # The open-sided cage leaves both tips and their pressure faces exposed.
    floor = [(-8,-11.6),(-6,-13.3),(0,-13.3),(1.6,-10.6),(10,-10.6),
             (13,-13.25),(16,-13.25),(16,13.25),(13,13.25),(10,10.6),
             (1.6,10.6),(0,13.3),(-6,13.3),(-8,11.6)]
    prism(floor,.015,2.63,resin,.74)
    box((-13.1,0,.76),(8.57,24.84,1.51),orange,.59,male)
    box((13.7,0,5.5),(3.61,25.95,8.53),resin,.81)
    box((-4,0,9.15),(8,24.8,1.68),resin,.79)
    roof = [(-6,-6.0),(0,-6.0),(2,-4.85),(9,-4.85),(12.5,-8.6),(15.2,-8.6),
            (15.2,8.6),(12.5,8.6),(9,4.85),(2,4.85),(0,6),(-6,6)]
    prism(roof,8.32,9.96,resin,.53)
    for side in (-1,1):
        box((-4,11.15*side,5.53),(8,4.3,8.75),resin,.51)
        box((12.34,10.7*side,5.53),(1.37,5.1,8.46),resin,.47)
        for x in (-6.0,-4.9,-3.8):
            box((x,side*9,10),( .53,4.22,.31),resin,.145)
        line([(-7.2,side*13.294,5.57),(-.7,side*13.294,5.57)],.046,black)
    # Reinforcement crown and inset traction channels.
    box((3.61,0,10.01),(21.24,7.31,.42),resin,.2)
    for i in range(3):
        for side in (-1,1):
            rib = box((-.6+3*i,side*1.55,10.23),(.97,3.58,.44),resin,.21)
            rib.rotation_euler.z = radians(32*side)
    box((-13.1,0,5.51),(9.68,26.34,8.84),orange,1.04,male)
    box((-8.75,0,5.53),(1.48,25.63,8.46),orange,.49,male)
    for x in (-15.9,-14.42,-12.94,-11.46):
        box((x,0,9.95),(.71,19,.51),orange,.25,male)
    prism([(-10,-2.07),(7.55,-2.07),(10,-1.21),(10,1.21),(7.55,2.07),(-10,2.07)],
          3.39,7.76,orange,.46,male)
    box((.5,0,7.73),(16.0,1.21,.17),accent,.08,male)
    tabs = []
    for side in (-1,1):
        shaft = [(x,6.61) for x in np.linspace(-10,1.23,19)]
        shaft += [(x,8.41) for x in np.linspace(1.23,-10,19)]
        beam = prism([(x,y*side) for x,y in shaft],3.08,7.98,orange,.31,male)
        bend = flex(beam,0,1,-8.6,.8,-side)
        tip = node('Press ear',parent=male)
        poly = [(.8,6.55),(9.98,6.55),(11.44,7.42),(11.44,8.66),(5,12.2),(.8,12.2)]
        prism([(x,y*side) for x,y in poly],2.97,8.08,orange,.31,tip)
        for i in range(4):
            box((1.53+i*1.06,9.47*side,8.097),(.53,3.94,.27),accent,.126,tip)
        punch = node('Opposed jaw',parent=stage,p=(3.35,0,5.53))
        box((0,side*.72,0),(2.7,1.44,4.51),rubber,.36,punch)
        box((0,side*2.59,0),(3.51,2.57,4.92),black,.42,punch)
        cyl((0,side*4.25,0),1.87,1.35,alloy,.16,punch,Y)
        cyl((0,side*35,0),1.34,60.4,chrome,.07,punch,Y)
        cyl((0,side*20,0),2.47,19.38,black,.21,punch,Y)
        for i in range(4):
            cyl((0,side*(11.08+i*.63),0),2.52,.28,alloy,.09,punch,Y)
        tabs.append((side,bend,tip,punch))

    def update(row):
        male.location.x = row[0]
        for (side,bend,tip,punch),q in zip(tabs,row[1:3]):
            bend(q)
            tip.location.y = -side*q
            punch.location.y = side*(12.2-row[4])
    return update


def battery():
    shoot((-19,0,1),(.38,-1,.88),69,5.8,(-.93,-.74,1.19),focus=(-11,-4,3),lens=86)
    shell = mat('Warm grey PC ABS',(.53,.495,.433),.392,grain=.13,scale=(8,8,8),coat=.095)
    porcelain = mat('Bone white ABS',(.728,.674,.576),.39,grain=.14,scale=(9,9,9))
    liner = mat('Charcoal well',(.054,.057,.06),.53,grain=.23)
    catch = mat('Safety red acetal',(.75,.064,.027),.36,grain=.15,coat=.14)
    wrap = mat('Blue foil',(.018,.172,.295),.32,.46,.14,coat=.25)
    copper = mat('Copper foil',(.84,.326,.092),.26,.74,.09,coat=.21)
    fabric = mat('Heathered indigo wool',(.071,.089,.141),.79,grain=.63,scale=(2,3,3),weave=.83)
    mattress = box((0,0,-35),(300,310,30),fabric,13)
    mattress.rotation_euler.z = -.21
    edge = node('Upholstery welt',parent=stage,p=(-10,36,-20))
    edge.rotation_euler.z = .29
    line([(-110,0,0),(110,0,0)],2.23,fabric,edge)
    hem = mat('Blue thread',(.11,.154,.222),.75,grain=.45)
    stitch((-100,-3.7,.14),(100,-3.7,.14),4,.16,hem,edge)
    # Face down. The keymat makes contact with the fabric.
    for x in np.arange(-55,92,10):
        for y in (-11,0,11):
            box((x,y,-18.69),(7.1,8.23,2.66),rubber,1.24)
    box((18,0,-15.65),(157,39.43,5.44),liner,2.47)
    box((18,0,-13.0),(156.9,39.58,.65),black,.28)
    box((18,0,-12.32),(157.28,39.78,.92),shell,.43)
    # Recessed tray and the reveal around the removable hatch.
    box((-28,0,-11.91),(54.3,31.6,1.23),liner,.36)
    for side in (-1,1):
        box((17.9,side*17.33,-6.21),(157.3,5.04,12.42),shell,1.92)
        box((-27,side*14.78,-7.02),(53.2,1.57,10.27),liner,.43)
        box((-27,side*14.37,-2.2),(53.3,1.87,.76),liner,.26)
        box((-3.6,side*10.14,-6.0),(7.92,9.37,12),shell,.66)
    box((-56.93,0,-6.16),(7.28,34.76,12.32),shell,1.39)
    box((49.5,0,-6.2),(93.32,35.39,12.4),shell,1.64)
    box((1.65,0,-.725),(3.3,31.5,1.45),shell,.28)
    box((2.22,0,-6.47),(1.63,10,9.5),liner,.29)
    box((-7.96,0,-6.28),(1.07,28.16,10.5),liner,.31)
    box((-52.79,0,-6.72),(1.24,28,9.97),liner,.35)
    # Real coil contacts and two opposing cells under the cover.
    for side in (-1,1):
        y = side*6.13
        cell = node('AAA',parent=stage,p=(-30.23,y,-6.57))
        cell.rotation_euler.z = 0 if side == 1 else pi
        cyl((0,0,0),4.57,40.6,wrap,.31,cell,X)
        cyl((15.6,0,0),4.592,8.2,copper,.13,cell,X)
        for x in (-19.7,10.63,11.23,19.57):
            cyl((x,0,0),4.60,.26,chrome,.067,cell,X)
        cyl((20.23,0,0),4.04,.31,chrome,.093,cell,X)
        cyl((20.62,0,0),1.67,.79,alloy,.13,cell,X)
        cyl((-20.36,0,0),3.80,.27,chrome,.085,cell,X)
        line([(-20.39-1.54*i/120,2.86*cos(i*pi/15),2.86*sin(i*pi/15))
              for i in range(121)],.171,chrome,cell)
        for i in range(3):
            cyl((-16.21+i*.79,0,0),4.581,.28,porcelain,.054,cell,X)
    for x in (9.6,10.92,12.24,13.56):
        box((x,0,.04),(.64,16.64,.33),shell,.154)
    for side in (-1,1):
        cyl((17.91,side*12.4,.011),1.75,.12,liner,.052)
        cyl((17.91,side*12.4,.09),1.36,.10,black,.039)
        for a in (0,pi/2):
            bit = box((17.91,side*12.4,.15),(.36,1.86,.08),rubber,.033)
            bit.rotation_euler.z = a+.23
    pivot = node('Toe seats',parent=stage,p=(-53,0,0))
    lid = node('Hatch',parent=pivot,p=(53,0,0))
    box((-30.53,0,-.85),(44.94,28.87,1.70),porcelain,.68,lid)
    box((-7.21,0,-.85),(2.38,10.03,1.70),porcelain,.50,lid)
    for side in (-1,1):
        cyl((-53,side*13.87,-.50),.59,2.21,black,.1,lid,Y)
        box((-28,side*13.43,-1.79),(40,1.15,.82),shell,.21,lid)
    for i in range(5):
        box((-11.6-i*1.38,0,.092),(.74,13.7-i*.53,.49),porcelain,.24,lid)
    # U return and cantilever. The rigid upper barb translates with its tip.
    box((-6.21,0,-5.38),(1.46,8.73,10.46),catch,.42,lid)
    box((-3.87,0,-10.05),(6.08,8.73,1.47),catch,.43,lid)
    stem = [(-1.98,z) for z in np.linspace(-10.76,-6.36,16)]
    stem += [(-.42,z) for z in np.linspace(-6.36,-10.76,16)]
    tongue = prism(stem,-4.36,4.36,catch,.25,lid,'y')
    bend = flex(tongue,2,0,-10.12,-6.6,-1)
    tip = node('Catch',parent=lid)
    barb = [(-1.98,-6.61),(-.366,-6.61),(1.8,-3),(1.8,-2),(-.20,-2),
            (-.20,2.63),(-2.81,2.63),(-2.81,.13),(-1.98,.13)]
    prism(barb,-4.36,4.36,catch,.19,tip,'y')
    for x in (-2.30,-1.58,-.86):
        box((x,0,2.66),(.37,7.23,.37),catch,.173,tip)
    # A follower presses parallel to the lid, above the fixed retaining lip.
    tool = node('Release slide',parent=lid)
    box((.63,0,1.61),(1.26,5.57,1.91),rubber,.21,tool)
    box((3.48,0,1.86),(4.56,5.28,2.57),alloy,.43,tool)
    cyl((6.36,0,1.86),1.48,2.06,black,.13,tool,X)
    cyl((35,0,1.86),1.1,56.74,chrome,.12,tool,X)
    for x in (2.38,4.46):
        cyl((x,0,3.16),.61,.18,black,.061,tool)
        cyl((x,0,3.25),.32,.026,rubber,.009,tool,n=6)
    # Small vacuum pickup. The bellows takes up spring displacement.
    cup = node('Bellows',parent=lid,p=(-31.6,0,0))
    lathe((0,0,0),[(6.12,.01),(6.21,.38),(4.11,1.49),(5.43,2.27),(3.7,3.3),
                     (4.49,4.06),(3.51,4.95),(2.2,4.95),(2.2,1.13),(5.8,.01)],rubber,cup,b=.12)
    mount = node('Vacuum head',parent=lid,p=(-31.6,0,4.86))
    cyl((0,0,.61),3.64,1.25,alloy,.19,mount)
    cyl((0,0,2.51),3.14,2.79,brass,.12,mount,n=6)
    cyl((0,0,4.56),2.6,1.54,black,.18,mount)
    cyl((0,0,40.19),1.7,70.43,chrome,.07,mount)
    def update(row):
        u,q,_,drive,p = row[:5]
        pivot.rotation_euler.y = u/53
        bend(q)
        tip.location.x = -q
        tool.location.x = -.20-p
        mount.location.z = 4.86+(u-drive)*(21.4/53)
        cup.scale.z = mount.location.z/4.86
    return update


update_scene = {'cableclip':cableclip,'buckle':buckle,'battery':battery}[name]()
digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
meta = dict(scene=name, render_sha256=digest, renderer_sha256=digest, resolution=int(width),
            samples=int(samples), engine='CYCLES', device='OPTIX', denoiser='OPTIX',
            blender=bpy.app.version_string, fps=24)
(out/'render_meta.json').write_text(json.dumps(meta,indent=2))
indices = range(int(start),int(end))
if os.environ.get('STILLS','').strip():
    indices = [int(f) for f in os.environ['STILLS'].split(',') if f.strip()]
for frame in indices:
    assert 0 <= frame < len(states)
    update_scene(states[frame].astype(float))
    sc.render.filepath = str(frames/f'{frame:04d}.png')
    bpy.ops.render.render(write_still=True)
    print('Completed',name,frame,flush=True)

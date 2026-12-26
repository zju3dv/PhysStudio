"""Cycles macro photography of the stored Warp configurations. World units are mm."""
import hashlib
import json
import os
import sys
from math import pi, sin, cos, radians
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector, Quaternion

name, root, start, end, width, samples = sys.argv[sys.argv.index('--')+1:]
out = Path(root)
frames = out/'frames'
frames.mkdir(exist_ok=True)
with np.load(out/'state.npz') as data:
    xyz, drive, throat, damage = [data[key] for key in ('xyz','drive','throat','damage')]
rng = np.random.default_rng(7481)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == 'OPTIX'
assert any(d.use and d.type == 'OPTIX' for d in prefs.devices), 'OptiX device required'
sc.cycles.device = 'GPU'
sc.cycles.samples = int(samples)
sc.cycles.max_bounces = 5
sc.cycles.diffuse_bounces = 2
sc.cycles.glossy_bounces = 3
sc.cycles.transparent_max_bounces = 9
sc.cycles.use_denoising = True
sc.cycles.denoiser = 'OPTIX'
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = .04
sc.cycles.sample_clamp_indirect = 4.
sc.render.use_persistent_data = True
sc.render.resolution_x = sc.render.resolution_y = int(width)
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGB'
sc.render.image_settings.color_depth = '8'
sc.render.image_settings.compression = 10
sc.view_settings.view_transform = 'AgX'
sc.view_settings.look = 'AgX - Medium High Contrast'
sc.view_settings.exposure = -.69 if name != 'zipper' else -.51
sc.world = bpy.data.worlds.new('Bounce')
sc.world.use_nodes = True
sc.world.node_tree.nodes['Background'].inputs[0].default_value = (.26,.31,.4,1)
sc.world.node_tree.nodes['Background'].inputs[1].default_value = .43
O = (0,0,0)
Y = (pi/2,0,0)
X = (0,pi/2,0)


def obj(label, data=None, parent=None, pos=O, rot=O):
    o = bpy.data.objects.new(label,data)
    sc.collection.objects.link(o)
    o.parent = parent
    o.location = pos
    o.rotation_euler = rot
    return o


def studio(target, az, el, span, roll=0, warmth=1):
    a,e = radians(az),radians(el)
    distance = span*2.72
    loc = Vector(target)+distance*Vector((sin(a)*cos(e),-cos(a)*cos(e),sin(e)))
    c = bpy.data.cameras.new('98 mm macro')
    c.lens = 36*distance/span
    c.clip_end = 4500
    c.dof.use_dof = True
    c.dof.focus_distance = distance
    c.dof.aperture_fstop = .012
    c.dof.aperture_blades = 9
    cam = obj('Macro',c,pos=loc)
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = (Vector(target)-loc).to_track_quat('-Z','Y') @ Quaternion((0,0,1),radians(roll))
    sc.camera = cam

    def softbox(p, size, power, color):
        l = bpy.data.lights.new('Diffusion frame','AREA')
        l.shape = 'RECTANGLE'
        l.size,l.size_y = size
        l.energy = power*10000
        l.color = color
        o = obj('Diffusion frame',l,pos=p)
        o.rotation_euler = (Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()

    softbox((-145,-96,245),(205,142),147,(1,.94-.06*warmth,.92-.15*warmth))
    softbox((156,72,136),(44,265),79,(.79,.91,1))
    softbox((-109,189,118),(27,240),69,(1,.92,.74))
    softbox((72,-224,70),(132,142),31,(.88,.94,1))
    if name == 'snack':
        softbox((-15,-145,12),(102,22),16,(1,.795,.584))


def material(label, rgb, rough=.34, metal=0, grain=0, coat=0, scale=4., stretch=None):
    m = bpy.data.materials.new(label)
    m.use_nodes = True
    t = m.node_tree
    s = t.nodes['Principled BSDF']
    s.inputs['Base Color'].default_value = (*rgb,1)
    s.inputs['Roughness'].default_value = rough
    s.inputs['Metallic'].default_value = metal
    s.inputs['Coat Weight'].default_value = coat
    if grain:
        link = t.links.new
        node = t.nodes.new
        v = node('ShaderNodeTexCoord').outputs['Object']
        if stretch:
            mult = node('ShaderNodeVectorMath')
            mult.operation = 'MULTIPLY'
            mult.inputs[1].default_value = stretch
            link(v,mult.inputs[0])
            v = mult.outputs[0]
        n = node('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = 4.
        n.inputs['Distortion'].default_value = .26
        link(v,n.inputs['Vector'])
        ramp = node('ShaderNodeValToRGB')
        for col, value, pos in zip(ramp.color_ramp.elements,(1-grain,1+grain),(.25,.75)):
            col.position = pos
            col.color = (*[i*value for i in rgb],1)
        link(n.outputs[0],ramp.inputs[0])
        link(ramp.outputs[0],s.inputs['Base Color'])
        b = node('ShaderNodeBump')
        b.inputs['Strength'].default_value = grain
        b.inputs['Distance'].default_value = .079
        link(n.outputs[0],b.inputs['Height'])
        link(b.outputs[0],s.inputs['Normal'])
    return m


def lamination(m, clear=False):
    # Embossed and stretched resin. Texture coordinates follow the moving web.
    t = m.node_tree
    node, link = t.nodes.new,t.links.new
    s = t.nodes['Principled BSDF']
    uv = node('ShaderNodeTexCoord').outputs['UV']
    normal = None
    for vec, amount, depth in [((14,7,1),.28,.57),((46,85,1),.17,.12),((380,380,1),.16,.022)]:
        mult = node('ShaderNodeVectorMath')
        mult.operation = 'MULTIPLY'
        mult.inputs[1].default_value = vec
        link(uv,mult.inputs[0])
        n = node('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = 1.
        n.inputs['Detail'].default_value = 2.4
        n.inputs['Distortion'].default_value = .48
        link(mult.outputs[0],n.inputs[0])
        bump = node('ShaderNodeBump')
        bump.inputs['Strength'].default_value = amount
        bump.inputs['Distance'].default_value = depth
        link(n.outputs[0],bump.inputs['Height'])
        if normal is not None:
            link(normal,bump.inputs['Normal'])
        normal = bump.outputs[0]
    link(normal,s.inputs['Normal'])
    link(normal,s.inputs['Coat Normal'])
    if clear:
        # Thin-wall approximation: straight-through rays and Fresnel reflection.
        trans = node('ShaderNodeBsdfTransparent')
        trans.inputs[0].default_value = (.92,.98,.975,1)
        fr = node('ShaderNodeFresnel')
        fr.inputs[0].default_value = 1.52
        link(normal,fr.inputs['Normal'])
        bias = node('ShaderNodeMath')
        bias.operation = 'ADD'
        bias.inputs[1].default_value = .055
        link(fr.outputs[0],bias.inputs[0])
        mix = node('ShaderNodeMixShader')
        link(bias.outputs[0],mix.inputs[0])
        link(trans.outputs[0],mix.inputs[1])
        link(s.outputs[0],mix.inputs[2])
        link(mix.outputs[0],t.nodes['Material Output'].inputs[0])
    return m


def printed(m, pixels):
    h,w = pixels.shape[:2]
    tex = bpy.data.images.new('Gravure ink',width=w,height=h,float_buffer=True)
    tex.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h,w,4),'f')
    rgba[:,:,:3] = pixels
    tex.pixels.foreach_set(rgba.ravel())
    tex.update()
    t = m.node_tree
    n = t.nodes.new('ShaderNodeTexImage')
    n.image = tex
    n.extension = 'EXTEND'
    t.links.new(n.outputs[0],t.nodes['Principled BSDF'].inputs['Base Color'])
    return m


def mesh(label, points, faces, m, bevel=0, smooth=False, parent=None, pos=O, rot=O, uv=None):
    me = bpy.data.meshes.new(label)
    me.from_pydata(np.asarray(points).reshape(-1,3).tolist(),[],faces)
    me.update()
    me.materials.append(m)
    if uv is not None:
        layer = me.uv_layers.new()
        ids = np.empty(len(me.loops),'i')
        me.loops.foreach_get('vertex_index',ids)
        layer.data.foreach_set('uv',np.asarray(uv,'f').reshape(-1,2)[ids].ravel())
    if smooth:
        me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    o = obj(label,me,parent,pos,rot)
    if bevel:
        b = o.modifiers.new('Polished edges','BEVEL')
        b.width = bevel
        b.segments = 3
        b.harden_normals = True
        o.modifiers.new('Surface normals','WEIGHTED_NORMAL')
    return o


def prism(points, z, height, m, b=.1, parent=None, rot=O, pos=O):
    p = list(points)
    if sum(a[0]*b0[1]-a[1]*b0[0] for a,b0 in zip(p,p[1:]+p[:1])) < 0:
        p.reverse()
    n = len(p)
    faces = [list(reversed(range(n))),list(range(n,2*n))]
    faces += [(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    verts = [(x,y,z+d) for d in (-height/2,height/2) for x,y in p]
    return mesh(m.name,verts,faces,m,b,False,parent,pos,rot)


def block(pos, size, m, b=.18, parent=None, rot=O):
    x,y,z = np.array(size)/2
    return prism([(-x,-y),(x,-y),(x,y),(-x,y)],0,z*2,m,b,parent,rot,pos)


def disk(pos, r, length, m, b=.08, rot=O, parent=None, count=56):
    return prism([(r*cos(a),r*sin(a)) for a in np.arange(count)*2*pi/count],0,length,m,b,parent,rot,pos)


def screw(pos, r, parent=None, rot=O):
    head = obj('Socket cap',parent=parent,pos=pos,rot=rot)
    disk(O,r,.5,steel,.12,parent=head)
    disk((0,0,.26),.48*r,.04,black,.01,parent=head,count=6)


def grid_faces(m,n,wrap=False):
    a = np.arange(m*n).reshape(m,n)
    if wrap:
        a = np.column_stack([a,a[:,0]])
    return np.stack([a[:-1,:-1],a[1:,:-1],a[1:,1:],a[:-1,1:]],2).reshape(-1,4).tolist()


def web(p, m, uv=None, wrap=False):
    h,w = p.shape[:2]
    if uv is None:
        uv = np.stack(np.meshgrid(np.linspace(0,1,h),np.linspace(0,1,w),indexing='ij'),-1)
    return mesh(m.name,p,grid_faces(h,w,wrap),m,smooth=True,uv=uv)


def replace(o,p):
    o.data.vertices.foreach_set('co',np.ascontiguousarray(p,dtype='f').ravel())
    o.data.update()


def tube(p, r, m, parent=None):
    curve = bpy.data.curves.new('Extrusion','CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = r
    curve.bevel_resolution = 3
    curve.use_fill_caps = True
    curve.materials.append(m)
    spline = curve.splines.new('POLY')
    spline.points.add(len(p)-1)
    o = obj('Extrusion',curve,parent)
    retube(o,p)
    return o


def retube(o,p):
    points = np.ones((len(p),4),'f')
    points[:,:3] = p
    o.data.splines[0].points.foreach_set('co',points.ravel())
    o.data.update_tag()


def refine(p, factor, axis):
    q = np.moveaxis(p,axis,0)
    t = np.arange((len(q)-1)*factor+1)/factor
    i = np.minimum(t.astype(int),len(q)-2)
    w = (t-i)[:,None,None]
    a,b = q[i],q[i+1]
    c,d = q[np.maximum(i-1,0)],q[np.minimum(i+2,len(q)-1)]
    return np.moveaxis(a+.5*w*((b-c)+w*((2*c-5*a+4*b-d)+w*(3*(a-b)+d-c))),0,axis)


steel = material('Satin stainless',(.43,.46,.49),.32,.84,.045)
black = material('Moulded graphite',(.014,.019,.023),.38,.09,.18)
rubber = material('TPU',(.033,.045,.045),.47,0,.19)
brass = material('Champagne PVD',(.76,.39,.11),.23,.84,.08)
cream = material('Bone enamel',(.81,.785,.675),.25,.13,.055,.24)
orange = material('Safety orange',(.95,.121,.016),.27,.08,.09,.2)


def zipper():
    studio((0,3,2),-5,62,182,-32,0)
    bed = material('Blasted blue steel',(.047,.059,.071),.48,.54,.27,scale=2.4)
    anod = material('Hard anodized rail',(.145,.177,.22),.3,.78,.16,scale=2,stretch=(.014,1,1))
    block((0,0,-8),(520,490,16),bed)
    for side in (-1,1):
        y = 61*side
        block((0,y,-.16),(480,17,1.3),black)
        block((0,y,.45),(480,15,1.6),anod,.5)
        for off in (-5.8,5.8):
            block((0,y+off,1.26),(480,.32,.12),steel,.04)
        for x0 in range(-122,130,38):
            disk((x0,y,1.29),3.35,.17,black)
            screw((x0,y,1.4),2.55)
        for j in range(4):
            block((0,side*(78+j*5),.06),(420,1.4,.19),black,.08)
    tape = material('Marine blue urethane',(.018,.115,.214),.41,.08,.19)
    piping = material('Azure ribs',(.035,.235,.404),.31,.1,.11)
    resin = material('Ivory acetal',(.805,.731,.55),.285,.08,.09,.2)
    guide = material('Smoked nickel',(.227,.257,.276),.23,.87,.065)
    # Molded feet wrap the rolled tape edge. Heads engage every half pitch.
    teeth = []
    paths = []
    surfaces = []
    profile = [(-1.28,2.84),(1.28,2.84),(1.46,2.25),(1.46,-1.9),
               (1.08,-2.34),(1.08,-3.46),(1.44,-3.83),(1.76,-4.25),
               (1.44,-4.7),(1.06,-4.97),(-1.06,-4.97),(-1.44,-4.7),
               (-1.76,-4.25),(-1.44,-3.83),(-1.08,-3.46),(-1.08,-2.34),
               (-1.46,-1.9),(-1.46,2.25)]
    for side in range(2):
        s = 1-2*side
        for i in range(-10+side,79,2):
            o = obj('Acetal link',rot=(0,0,side*pi))
            body = prism(profile,0,2.96,resin,.19,o)
            block((0,.12,1.5),(1.52,3.85,.27),resin,.13,o)
            disk((0,1.03,1.64),.39,.03,cream,.011,parent=o,count=24)
            teeth.append((o,side,i+10,body))
        a = web(np.zeros((89,5,3)),tape)
        mod = a.modifiers.new('Tape gauge','SOLIDIFY')
        mod.thickness = .9
        mod.offset = 0
        surfaces.append(a)
        for d,r,m in [(2.46,.83,piping),(4,.23,tape),(4.72,.23,tape),(6,.34,orange),
                      (6.72,.16,cream),(14.2,.18,piping),(15.1,.22,piping),(16,.52,tape)]:
            paths.append((tube(np.zeros((89,3)),r,m),side,d))

    slider = obj('Die cast fork')
    plan = [(-14,-13.1),(6,-7),(14,-7),(14,7),(6,7),(-14,13.1)]
    prism(plan,.48,.96,guide,.34,slider)
    for sense,span in ((1,13.75),(-1,25.2)):
        prism([(sense*13.8,.02),(sense*18.8,.02),(sense*13.8,.958)],
              0,span,guide,.045,slider,rot=Y)
    nose = [(-14,-4.69),(-1,-.7),(0,0),(-1,.7),(-14,4.69)]
    prism(nose,2.96,4.26,steel,.34,slider)
    prism([(-13,-3.24),(-3,0),(-13,3.24)],5.1,.28,guide,.13,slider)
    for s in (-1,1):
        wing = [(-14,13.18),(6,7.08),(14,7.08),(14,3.3),(6,3.3),
                (-12.65,8.89),(-14,9.7)]
        prism([(x,y*s) for x,y in wing],4.94,1.32,steel,.37,slider)
        lip = [(-14,13.18),(6,7.08),(14,7.08),(14,6.57),(6,6.57),(-14,12.67)]
        prism([(x,y*s) for x,y in lip],3.88,1.54,guide,.18,slider)
        tube([(-12,s*11.78,5.6),(6,s*6.29,5.6),(12,s*6.29,5.6)],.16,guide,slider)
        screw((-10.65,s*10.3,5.58),.9,slider)
    block((9.3,0,5.1),(5.8,11.9,1.92),guide,.76,slider)
    for y in (-2.3,2.3):
        block((9.3,y,7.01),(4.8,1.49,5.53),steel,.66,slider)
    disk((9.3,0,8.06),1.12,7.3,brass,.16,Y,slider)
    screw((9.3,-3.72,8.06),1.21,slider,Y)
    # A clevis on the linear feed stage leaves the Y throat exposed.
    block((9.3,0,12.44),(3.58,2.7,11.4),orange,.68,slider)
    disk((9.3,0,18),3.6,3.9,steel,.45,parent=slider)
    disk((9.3,0,21),2.69,3,black,.25,parent=slider)
    disk((9.3,0,166),2.24,289,guide,.16,parent=slider)

    def update(f):
        slider.location.x = drive[f,0,0]
        p = xyz[f].reshape(2,69,5,3)
        extra = np.arange(1,11)[None,:,None,None]*np.array([3.2,0.,0.])
        strips = np.concatenate([p[:,:1]-extra[:,::-1],p,p[:,-1:]+extra],axis=1)
        surf = strips.copy()
        surf[:, :, 0] = .38*strips[:,:,0]+.62*strips[:,:,1]
        for i,o in enumerate(surfaces):
            replace(o,surf[i])
        for o,i,d in paths:
            j = min(int(d//4),3)
            q = strips[i,:,j]+(d/4-j)*(strips[i,:,j+1]-strips[i,:,j])
            if 3<d<16:
                q[:,2]+=.441
            retube(o,q)
        for o,i,j,body in teeth:
            a = strips[i,j,0]
            o.location = a
            # Quasistatic flattening of the two cam faces in contact.
            indent = 0
            for k in (j-1,j+1):
                if 0<=k<89:
                    b = strips[1-i,k,0]
                    dy = (abs(a[1]-b[1])-8.5)/1.14
                    if abs(dy)<1:
                        indent = max(indent,3.52-.64*dy*dy-abs(a[0]-b[0]))
            body.scale.x = 1-min(.17,indent/3.52)
    return update


def citrus(position,r,h,hue):
    # Radial pulp vesicles, pith and translucent membranes on the cut face.
    y,x = np.mgrid[-1:1:384j,-1:1:384j]
    a = np.arctan2(y,x)+rng.random()*6
    d = np.hypot(x,y)
    sector = a*5.5+.07*np.sin(a*3)+.065*np.cos(12*d+a*4)
    fleck = np.sin(a*165+4*d)*np.sin(d*43+np.cos(38*a))
    color = np.array(hue)
    values = .94+.14*fleck+.11*rng.normal(size=x.shape)+.14*np.cos(2*sector)
    image = values[:,:,None]*color
    image[(np.abs(np.sin(sector))*d<.038)|(d<.127)|(d>.848)] = (1.,.754,.38)
    image[d>.95] = color*.95
    image += rng.random(image.shape)*.022
    for angle in rng.uniform(-pi,pi,5):
        xx,yy = x*cos(angle)+y*sin(angle),y*cos(angle)-x*sin(angle)
        pit = ((xx-rng.uniform(.27,.58))/.105)**2+(yy/.042)**2
        image[pit<1] = (.988,.792,.416)
    image *= (.97+.09*np.sin(7*a+4*d))[:,:,None]
    pulp = printed(material('Juice sacs',hue,.31,0,.4,.27),image)
    skin = material('Zest',hue,.41,0,.4,scale=2.5)
    parent = obj('Citrus',pos=position)
    disk((0,0,h*.5),r,h,skin,.91,parent=parent,count=92)
    for z in (h*.35,h*.68):
        disk((0,0,z),r+.09,.26,skin,.12,parent=parent)
    a = np.linspace(0,2*pi,109)
    rad = np.linspace(.001,r,20)[:,None]
    X0,Y0 = rad*np.cos(a),rad*np.sin(a)
    z = h+.06+.34*(1-(rad/r)**2)+rng.uniform(0,.1,X0.shape)
    face = web(np.stack([X0,Y0,z],-1),pulp,np.stack([X0,Y0],-1)/r*.5+.5)
    face.parent = parent


def ziplock():
    studio((0,28,8),12,37,211,1,.58)
    counter = material('Honed limestone',(.42,.452,.413),.6,0,.29,scale=.52)
    mint = material('Celadon enamel',(.215,.431,.407),.32,.16,.07,.22)
    block((0,0,-14),(620,620,14),counter)
    block((0,44,-3.57),(196,157,6.9),mint,3.35)
    block((0,44,-.27),(185,146,.51),cream,.25)
    for s in (-1,1):
        for j in range(26):
            disk((s*87,-20+j*5.1,-.003),.68,.04,rubber,.01,count=18)
        for y in (-26,114):
            screw((s*94,y,-.16),1.65)
    for j in range(3):
        for i in range(2):
            hue = [(.91,.215,.014),(.87,.431,.018),(.74,.062,.018)][(i+j)%3]
            citrus(((j-1)*33,39+i*31,.4),15.14,11.65,hue)
    film = lamination(material('Clear polyethylene',(.52,.735,.706),.214,.34,0,.39),True)
    frosted = material('Thermal bond',(.53,.76,.68),.28,.16,.24,.22)
    frosted.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value=.61
    blue = material('Petrol green zip',(.003,.114,.165),.22,.12,.065,.37)
    bright = material('Aqua masterbatch',(.008,.51,.42),.26,.1,.045,.31)
    peach = material('Tangerine socket',(.975,.118,.019),.27,.06,.08,.24)
    base = np.array([[[-80,-12,.19],[-80,110,.19]],[[80,-12,.19],[80,110,.19]]])
    web(base,film)
    block((0,0,.44),(160,4.6,.39),blue,.18)
    for sign in (-1,1):
        tube([(-80,sign*2.2,.38),(80,sign*2.2,.38)],.33,bright)
    tube([(-80,0,1.33),(80,0,1.33)],1.05,bright)
    for y in [-11.6,-10.7,-9.8,-8.9]:
        tube([(-80,y,.31),(80,y,.31)],.15,blue)
    u,v = np.mgrid[-80:80:321j,-10:110:241j]
    wrinkles = (.22*np.sin(.65*u+.2*v+np.sin(v*.65))+.19*np.cos(.36*v+.82*u)
                +.21*np.cos(.31*u+v*.41)) * np.clip((v-4)/18,0,1)
    wrinkles *= np.clip(np.minimum(77-abs(u),106-v)/10,0,1)
    def skin(f):
        p = refine(refine(xyz[f].reshape(65,49,3),5,0),5,1)
        p[:,:,2] += wrinkles
        return p
    p = skin(0)
    sheet = web(p,film)
    # The side weld closes the gap between the two laminates near the rail.
    for edge in (0,-1):
        lip = p[edge,:52]
        lower = lip.copy()
        lower[:,2] = .2
        web(np.stack((lower,lip)),frosted)
    welds = []
    for sel in (np.s_[:7,:,:],np.s_[-7:,:,:],np.s_[:,-7:,:]):
        welds.append((web(p[sel]+[0,0,.034],frosted),sel))
    rails = []
    for sign in (-1,1):
        for k in range(3):
            rails.append((tube(p[0],.125,frosted),0,(sign,k)))
    for j,r,m in [(0,.31,bright),(2,.12,blue),(4,.135,blue),(6,.15,bright),
                  (15,.195,blue),(18,.33,bright),(21,.38,blue),(24,.17,bright),(27,.13,blue),
                  (235,.116,frosted),(237,.14,frosted),(239,.13,frosted)]:
        rails.append((tube(p[:,j],r,m),j,None))
    hooks = []
    for s in (-1,1):
        for depth,offset,r,m in [(-.31,.21,.29,peach),(-.61,.18,.29,peach),
                                 (-.97,0,.48,peach)]:
            hooks.append((tube(p[:,20],r,m),s,depth,offset))
    shoe = obj('Suction manifold')
    block((0,0,.52),(25,5.65,1.04),rubber,.48,shoe)
    block((0,0,2.26),(26,6.15,2.86),steel,.79,shoe)
    block((0,0,3.87),(19,5.78,1.05),blue,.4,shoe)
    for side in (-1,1):
        screw((11*side,0,3.59),1.05,shoe)
    for z,r,h,m in [(5.7,3.5,3,brass),(7.5,3.21,1.3,black),(9.1,2.73,2,steel),
                    (145,1.93,271,steel),(16,2.6,2,blue),(18,2.6,1,blue)]:
        disk((0,0,z),r,h,m,parent=shoe)
    roller = obj('Compression wheel carriage')
    wheel = obj('Wheel',parent=roller)
    disk(O,11,10.2,rubber,.65,Y,wheel)
    disk((0,-5.14,0),8.57,.79,steel,.33,Y,wheel)
    disk((0,-5.58,0),6.84,.34,blue,.16,Y,wheel)
    for angle in np.arange(8)*pi/4:
        disk((5.1*cos(angle),-5.82,5.1*sin(angle)),.86,.18,black,.06,Y,wheel)
    disk((0,-7.2,0),3.6,3.6,brass,.31,Y,roller)
    disk((0,-10.5,0),2.41,4,steel,.3,Y,roller)
    block((0,-14.3,0),(9,5.1,12),steel,1.9,roller)
    screw((0,-17,0),2.76,roller,Y)
    block((0,-18.5,8),(8,6,18),blue,1.64,roller)
    disk((0,-132,13),3.06,228,steel,.22,Y,roller)

    def update(f):
        q = skin(f)
        replace(sheet,q)
        for o,sel in welds:
            replace(o,q[sel]+[0,0,.034])
        for o,j,edge in rails:
            if edge:
                s,k = edge
                retube(o,q[1+2*k if s<0 else -2-2*k]+[0,0,.056])
            else:
                retube(o,q[:,j]+[0,0,.057])
        half = np.interp(np.arange(321)/5,np.arange(65),throat[f])
        for o,s,z,d in hooks:
            points = q[:,20].copy()
            points[:,1] += s*(half+d)
            points[:,2] += z
            retube(o,points)
        shoe.location = Vector(drive[f,0])+Vector((0,-7.5,3.32))
        roller.location = (drive[f,1,0],0,14.12)
        wheel.rotation_euler.y = (drive[f,1,0]+97)/11
    return update


def artwork():
    """Original sunrise, mountain and scalloped waves in gravure ink."""
    y,x = np.mgrid[-16:136:1520j,-60:60:1200j]
    night,vermilion = (.013,.022,.084),(.82,.037,.026)
    gold,ivory = (.99,.51,.081),(.993,.86,.542)
    col = np.full((*x.shape,3),night)
    col[y>49] = vermilion
    sun = np.hypot(x-5,y-87)
    col[sun<31] = gold
    col[(sun<28)&(np.mod(y,2.3)>.34)] = (1.,.733,.226)
    for x0,y0,w in [(-37,103,18),(36,88,12),(-31,80,21),(32,110,19)]:
        for j in range(3):
            col[((x-x0+6*sin(3*j))/(w-j*3))**2+((y-y0+2*j)/.63)**2<1]=ivory
    hill = 85-.57*abs(x+12)+1.4*np.sin(x*.34)+.63*np.sin(x*.67)
    col[y<hill]=night
    col[(y<hill)&(y>72-.23*abs(x+14)+2.4*np.cos(.95*x)+1.4*np.sin(.39*x))]=ivory
    for i in range(7):
        cy = 51-i*8.3+3*np.sin(.093*x+i*.38)
        rad = np.hypot((x+12*(i%2))%24-12,y-cy)
        inside = (rad<13)&(y>=cy-8)
        col[inside] = [(.014,.096,.205),(.018,.05,.117),(.013,.169,.213)][i%3]
        col[inside&(rad%2.32<.44)] = ivory if i in (1,4) else gold
    for x0,y0,angle in [(-30,94,.16),(25,99,-.27),(17,102,-.03),(34,92,.41)]:
        u,v = (x-x0)/5,(y-y0)/3
        col[(abs(u)<1)&(abs(v-.93*abs(u)-angle*u)<(.21-.19*abs(u)))] = night
    col[(abs(x)>54)|(y<-1)|(y>125)]=night
    col[(abs(abs(x)-54)<.41)|(abs(y-124)<.42)|(abs(y+2)<.47)]=gold
    col[(y<-6)&(y>-14)]=vermilion
    col[(abs(y+7)<.41)|(abs(y+13)<.54)]=gold
    col[(y>127)&(y<134)]=vermilion
    col[abs(y+3)<.21]=ivory
    return col


def snack():
    studio((0,11,10),-8,32,210,3,1)
    oak = material('Oiled oak',(.412,.231,.116),.49,0,.38,scale=.72,stretch=(.032,1,1))
    for j in range(-3,4):
        block((rng.uniform(-40,40),j*84,-7),(680,83.82,14),oak,.24)
    glazed = material('Glazed stoneware',(.234,.341,.315),.23,.09,.27,.28)
    dish = obj('Small plate',pos=(132,53,0))
    disk((0,0,3),58,5.6,glazed,2.1,parent=dish,count=128)
    a = np.linspace(0,2*pi,150)
    for r,z,k,m in [(56,6,2.3,glazed),(56,8.19,.34,cream),(49,5.8,.42,cream)]:
        tube(np.column_stack([r*np.cos(a),r*np.sin(a),np.full(a.shape,z)]),k,m,dish)
    crisp = material('Sea salt crisps',(.871,.375,.054),.52,0,.5,scale=1.76)
    salt = material('Crystals',(.91,.771,.485),.38)
    def chip(pos, size, rot):
        r,a = np.mgrid[.002:1:21j,0:2*pi:77j]
        x = size*r*np.cos(a)*(1+.047*np.sin(a*7))
        y = size*.8*r*np.sin(a)
        z = .011*(x*x-y*y)+.17*np.sin(3*x)+rng.uniform(-.18,.18,x.shape)
        w = web(np.stack([x,y,z],-1),crisp)
        w.location = pos
        w.rotation_euler = rot
        w.modifiers.new('Fried edge','SOLIDIFY').thickness=.69
        for j in range(8):
            ix = rng.integers(2,18),rng.integers(1,76)
            block((x[ix],y[ix],z[ix]+.12),(.42,.41,.32),salt,.09,w,(0,.25,j))
    # Broken, corrugated crisps settle into the shallow taper near the score.
    # Their upper faces fit below the initial fill envelope.
    spiced = material('Paprika',(.925,.318,.043),.52,0,.43,scale=1.1)
    for j,cx in enumerate([-31,-15,0,16,31]):
        radius,theta = np.mgrid[.005:1:19j,0:2*pi:69j]
        dx = (6.6+.48*sin(j))*radius*np.cos(theta)
        y0 = 10.2+.72*cos(j)+5.91*radius*np.sin(theta)
        z0 = 1.31+.022*(y0-1)**2+.13*np.cos(3*dx)+.11*np.sin(5*theta)*radius
        shard = web(np.stack((dx+cx,y0,z0),-1),spiced if j%2 else crisp)
        shard.modifiers.new('Cut edge','SOLIDIFY').thickness=.32
    for x in [-33,-12,10,32]:
        chip((x,19,3.45),10,(.09,0,x*.014))
        chip((x,29,9),11,(.33,.06,.21))
    for j,(cx,cy) in enumerate([(110,28),(103,59),(130,78),(132,47),(120,63),(102,39)]):
        chip((cx,cy,9.2+j*1.65),16,(.07,.12,j))
    chip((-85,11,3.12),17,(0,.05,-.34))
    chip((-98,34,3.15),16,(.11,.04,1.1))
    for j in range(40):
        x,y = rng.uniform(-104,-69),rng.uniform(-31,9)
        d = rng.uniform(.2,1.4)
        block((x,y,d*.24),(1.82*d,d,.5*d),crisp,.12,None,(0,.07,x))
    foil = printed(lamination(material('Metallised print',(.25,.04,.062),.305,.32,0,.34)),artwork())
    lining = material('Aluminium barrier',(.58,.538,.473),.36,.68,.13)
    block((0,68,.49),(120,136,.83),lining,.36)
    u,v = np.mgrid[-60:60:361j,0:136:273j]
    s,t = np.mgrid[-60:60:361j,-16:0:33j]
    jag = rng.uniform(-.34,.34,len(u))+.28*np.sin(u[:,0]*.71)
    edge = np.maximum(np.clip((abs(u)-53)/3,0,1),np.clip((v-124)/3,0,1))
    emboss = .112*edge*np.cos(v*5.51+u*3.1)
    crease = .65*np.sin(.29*u+.5*v+np.sin(.42*v))+.26*np.sin(.8*v-.66*u)
    crease *= .21+.61*np.exp(-((abs(u)-45)/8)**2)+.29*np.exp(-((v-15)/9)**2)
    crease *= np.clip((54-abs(u))/4,0,1)*np.clip((126-v)/6,0,1)
    def split(f):
        tab = refine(refine(xyz[f,:305].reshape(61,5,3),6,0),8,1)
        body = refine(refine(xyz[f,305:].reshape(61,35,3),6,0),8,1)
        # Bonded edge samples share a position until the cohesive zone fails.
        failed = damage[f]>=1
        blend = np.interp(np.arange(361)/6,np.arange(61),failed.astype(float))[:,None]
        lip = (tab[:,-1]+body[:,0])*.5
        tab[:,-1] = lip+(tab[:,-1]-lip)*blend
        body[:,0] = lip+(body[:,0]-lip)*blend
        notch = np.maximum(0,1-(u[:,0]+60)/5)*1.9
        tab[:,-1,1] += jag-notch
        body[:,0,1] += jag+notch
        tab[:,:,2] += .119*np.cos(s*4.51)*np.clip((-t-2)/4,0,1)
        body[:,:,2] += (crease+emboss)*np.clip(v/5,0,1)
        return body,tab
    p,q = split(0)
    body = web(p,foil,np.stack([(u+60)/120,(v+16)/152],-1))
    tab = web(q,foil,np.stack([(s+60)/120,(t+16)/152],-1))
    for o in (body,tab):
        o.data.materials.append(lining)
        mod = o.modifiers.new('Foil laminate','SOLIDIFY')
        mod.thickness = .17
        mod.material_offset = 1
        mod.material_offset_rim = 1
    tool = obj('Tear grip')
    block((-1,0,-.51),(6,16,.78),steel,.26,tool)
    block((-1,0,.51),(6,16,.78),rubber,.29,tool)
    block((-2,0,2.17),(8,16.5,2.85),steel,.57,tool)
    block((-6.5,0,1.95),(4,16.5,5.1),black,.62,tool)
    block((-4.64,0,4.22),(5,14.6,1.34),orange,.5,tool)
    for j in (-5,5):
        screw((-4.5,j,4.91),1.27,tool)
    disk((-4.6,0,6.2),2.4,3.42,steel,.19,parent=tool)
    disk((-4.6,0,8.5),3.05,1.79,brass,.24,parent=tool)
    arm = obj('Linear drive')
    block((0,-139,11.6),(6.6,285,4.8),black,1.38,arm)
    block((0,-138,13.8),(2.8,275,.84),brass,.37,arm)
    screw((0,0,14.03),2.02,arm)

    def update(f):
        p,q = split(f)
        replace(body,p)
        replace(tab,q)
        tool.location = drive[f,0]
        a = drive[f,1,0]
        tool.rotation_euler.z = a
        arm.location = Vector(tool.location)-Vector((4.6*cos(a),4.6*sin(a),0))
    return update


update = {'ziplock':ziplock,'zipper':zipper,'snack':snack}[name]()
sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
meta = dict(scene=name,render_sha256=sha,sha256=sha,resolution=int(width),samples=int(samples),
            blender=bpy.app.version_string,engine='Cycles',device='OPTIX',denoiser='OPTIX')
(out/'render_meta.json').write_text(json.dumps(meta,indent=2))
indices = range(int(start),int(end))
if os.environ.get('STILLS'):
    indices = [int(k) for k in os.environ['STILLS'].split(',') if k.strip()]
for f in indices:
    if not 0 <= f < 144:
        raise ValueError(f)
    update(f)
    sc.render.filepath = str(frames/f'{f:04d}.png')
    bpy.ops.render.render(write_still=True)

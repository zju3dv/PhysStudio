"""Cycles tabletop photography. All construction dimensions are millimetres."""
import hashlib
import json
import os
import sys
from math import sin, cos, pi, radians, atan2, hypot
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector

S = .01
ORIGIN = (0,0,0)
AX = (0,pi/2,0)
AY = (pi/2,0,0)
rng = np.random.default_rng(7241)


def at(p):
    return Vector(p)*S


def node(name, p=ORIGIN, parent=None, rot=ORIGIN, data=None):
    o = bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(o)
    o.parent = parent
    o.rotation_euler = rot
    o.location = at(p)
    return o


def finish(name,c,rough=.32,metal=0,coat=0,grain=None,vein=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    bs = t.nodes.get('Principled BSDF')
    def link(a,b):
        t.links.new(a,b)
    for key,v in [('Base Color',(*c,1)),('Roughness',rough),('Metallic',metal),
                  ('Coat Weight',coat),('Coat Roughness',.19)]:
        bs.inputs[key].default_value = v
    uv = t.nodes.new('ShaderNodeTexCoord').outputs['Object']
    def noise(period,detail):
        vec = t.nodes.new('ShaderNodeVectorMath')
        vec.operation = 'MULTIPLY'
        link(uv,vec.inputs[0])
        vec.inputs[1].default_value = tuple(1/(np.array(period)*S))
        n = t.nodes.new('ShaderNodeTexNoise')
        link(vec.outputs[0],n.inputs[0])
        n.inputs['Scale'].default_value = 1.
        n.inputs['Detail'].default_value = detail
        return n.outputs['Fac']
    if vein:
        # Stretched pore clusters over slower bands of heartwood.
        a = noise(vein,4.)
        b = noise(np.array(vein)*[.31,.12,.25],2.8)
        mix = t.nodes.new('ShaderNodeMixRGB')
        mix.inputs[0].default_value = .34
        link(a,mix.inputs[1])
        link(b,mix.inputs[2])
        ramp = t.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements.remove(ramp.color_ramp.elements[1])
        for i,(pos,gain) in enumerate([(.28,.16),(.415,.51),(.48,.77),(.54,1.09),(.63,1.54),(.8,1.8)]):
            e = ramp.color_ramp.elements.new(pos) if i else ramp.color_ramp.elements[0]
            e.position = pos
            e.color = (*[v*gain for v in c],1.)
        link(mix.outputs[0],ramp.inputs[0])
        link(ramp.outputs[0],bs.inputs['Base Color'])
    if grain:
        size,strength,depth = grain
        n = noise(np.broadcast_to(size,3),2.5)
        bump = t.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = strength
        bump.inputs['Distance'].default_value = depth*S
        link(n,bump.inputs['Height'])
        link(bump.outputs[0],bs.inputs['Normal'])
        remap = t.nodes.new("ShaderNodeMapRange")
        remap.inputs['To Min'].default_value = rough*.68
        remap.inputs['To Max'].default_value = min(1.,rough*1.36)
        link(n,remap.inputs[0])
        link(remap.outputs[0],bs.inputs["Roughness"])
    return m


def stock(name,c):
    return finish(name,c,.73,grain=((.36,.16,.23),.37,.035))


def poly(name,v,f,m,p=ORIGIN,parent=None,rot=ORIGIN,b=0,smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata((np.array(v)*S).tolist(),[],f)
    data.materials.append(m)
    data.update()
    o = node(name,p,parent,rot,data)
    if smooth:
        data.polygons.foreach_set("use_smooth",np.ones(len(f),dtype=bool))
    if b:
        mod = o.modifiers.new("Milled fillets","BEVEL")
        mod.width = b*S
        mod.segments = 5
        mod.harden_normals = True
        mod.limit_method = 'ANGLE'
        mod.angle_limit = .42
        o.modifiers.new("Weighted highlights","WEIGHTED_NORMAL")
    return o


def prism(profile,d,m,p=ORIGIN,parent=None,rot=ORIGIN,b=0):
    n = len(profile)
    v = [(x,y,z) for z in (-d/2,d/2) for x,y in profile]
    f = [list(range(n))[::-1],list(range(n,n*2))]
    f.extend((i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n))
    return poly(m.name,v,f,m,p,parent,rot,b)


def box(p,d,m,b=0,r=0,parent=None,rot=ORIGIN):
    x,y,z = np.array(d)/2
    shape = []
    for i,(a,c) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
        if r:
            for u in np.linspace(i*pi/2,(i+1)*pi/2,11):
                shape.append(((x-r)*a+r*cos(u),(y-r)*c+r*sin(u)))
        else:
            shape.append((a*x,c*y))
    return prism(shape,2*z,m,p,parent,rot,b)


def disk(p,r,d,m,b=0,parent=None,rot=ORIGIN,n=80):
    shape = [(r*cos(2*pi*i/n),r*sin(2*pi*i/n)) for i in range(n)]
    o = prism(shape,d,m,p,parent,rot,b)
    if n>12:
        for i in range(2,n+2):
            o.data.polygons[i].use_smooth = True
    return o


def lathe(profile,m,p=ORIGIN,parent=None,rot=ORIGIN,n=112):
    v = [(r*cos(2*pi*i/n),r*sin(2*pi*i/n),z) for r,z in profile for i in range(n)]
    f = [(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
         for i in range(n) for j in range(len(profile)-1)]
    return poly('Turned '+m.name,v,f,m,p,parent,rot,smooth=True)


def wire(points,r,m,parent=None,soft=False):
    c = bpy.data.curves.new(m.name,'CURVE')
    c.dimensions = '3D'
    c.bevel_depth = r*S
    c.bevel_resolution = 5
    c.resolution_u = 5
    c.use_fill_caps = True
    s = c.splines.new("BEZIER" if soft else "POLY")
    if soft:
        s.bezier_points.add(len(points)-1)
        for a,p in zip(s.bezier_points,points):
            a.co = at(p)
            a.handle_left_type = a.handle_right_type = 'AUTO'
    else:
        s.points.add(len(points)-1)
        for a,p in zip(s.points,points):
            a.co = (*at(p),1)
    c.materials.append(m)
    return node(m.name,parent=parent,data=c)


def lamp(p,target,power,w,h,color):
    light = bpy.data.lights.new("Window",'AREA')
    light.energy = power
    light.shape = 'RECTANGLE'
    light.size,light.size_y = w*S,h*S
    light.color = color
    obj = node('Window',p,data=light)
    obj.rotation_euler = at(np.subtract(target,p)).to_track_quat('-Z','Y').to_euler()


def ease(t,a,b):
    u = min(1,max(0,(t-a)/(b-a)))
    return u*u*(3-2*u)


def view(p,az,el,span,stop=8,lens=68):
    az,el = radians(az),radians(el)
    d = Vector((sin(az)*cos(el),-cos(az)*cos(el),sin(el)))
    distance = span*lens/36*S
    cam.location = at(p)+d*distance
    cam.rotation_euler = (-d).to_track_quat('-Z','Y').to_euler()
    cam.data.lens = lens
    cam.data.dof.focus_distance = distance
    cam.data.dof.aperture_fstop = stop


def materials():
    global steel,chrome,nickel,gold,ink,black,ivory,walnut,green,coral,teal
    steel = finish("Hairline steel",(.49,.525,.54),.295,.92,grain=((2.6,.048,.065),.18,.004))
    chrome = finish("Rhodium",(.68,.73,.77),.155,.99,grain=((.65,.06,.09),.09,.002))
    nickel = finish("Burnished nickel",(.128,.151,.17),.235,.92,grain=(.15,.07,.004))
    gold = finish("Champagne brass",(.78,.452,.165),.242,.91,grain=((.8,.09,.07),.12,.003))
    ink = finish("Blue black lacquer",(.009,.022,.039),.217,.13,.42)
    black = finish("Grip",(.012,.014,.015),.51,grain=(.27,.22,.021))
    ivory = stock("Cotton rag",(.88,.816,.657))
    walnut = finish("Oiled walnut",(.222,.074,.028),.315,0,.19,((2.,.21,.18),.21,.026),(74,5,4))
    green = finish("Racing green enamel",(.014,.102,.076),.225,.32,.39,grain=(.6,.065,.009))
    coral = stock('Persimmon',(.73,.155,.082))
    teal = stock('Lagoon',(.027,.29,.32))


def desktop(z,wood,turn=0):
    box((0,0,z-20),(2400,2400,40),wood,rot=(0,0,turn))


def pen(p,angle,paint):
    body = node('Fountain pen',p,rot=(0,0,angle))
    lathe([(.1,0),(1.9,.1),(2.8,1),(3.65,4),(4.6,13),(4.85,23),
           (5.,75),(5.36,77),(5.36,117),(5.17,120),(4.8,121),(.1,121)],paint,
          parent=body,rot=AX)
    for x,w,r in [(9,1.1,4.52),(76,2,5.51),(79,.6,5.5),(115,.65,5.43),(121,.74,4.75)]:
        disk((x,0,0),r,w,gold,.12,body,AX)
    box((100,0,5.97),(34,1.94,.85),gold,.28,.9,body)
    disk((115,0,5),1.35,2.6,gold,.34,body)


def lighting(y=0):
    target = (0,y,3)
    lamp((-178,y-62,221),target,137,163,119,(1,.796,.603))
    lamp((68,y+145,126),target,58,163,29,(1,.914,.78))
    lamp((159,y-40,96),target,37,48,197,(.664,.81,1))
    lamp((-42,y-181,56),target,17,184,36,(.89,.95,1))


def formed_wire():
    # Bevelled flat wire swept around the crown and both bends.
    section = [(-.16,-.188),(-.135,-.214),(.135,-.214),(.16,-.188),
               (.16,.188),(.135,.214),(-.135,.214),(-.16,.188)]
    def sweep(legs):
        left,right = legs.copy()
        left[:,0] -= 5.8
        right[:,0] = 5.8-right[:,0]
        z = left[0,1]
        fillet = [(-5.52+.28*cos(a),z-.28+.28*sin(a)) for a in np.linspace(pi,pi/2,7)]
        center = np.vstack((left[:0:-1],fillet,np.array(fillet)[::-1]*[-1,1],right[1:]))
        t = np.gradient(center,axis=0)
        t /= np.maximum(1.e-8,np.linalg.norm(t,axis=1,keepdims=True))
        return np.array([(x-dz*r,y,h+dx*r) for (x,h),(dx,dz) in zip(center,t) for r,y in section])
    v = sweep(states['legs'][0])
    fs = [(j+i,j+(i+1)%8,j+8+(i+1)%8,j+i+8) for j in range(0,len(v)-8,8) for i in range(8)]
    fs += [list(range(8))[::-1],list(range(len(v)-8,len(v)))]
    obj = poly("Clinching wire",v,[face[::-1] for face in fs],chrome)
    def update(frame):
        obj.data.vertices.foreach_set("co",(sweep(states['legs'][frame])*S).astype('f').ravel())
        obj.data.update()
    return update


def stapler():
    desktop(-13.2,walnut,-.21)
    lighting(22)
    pen((-116,83,-7.75),-.83,ink)
    pad = finish("Chamois",(.39,.184,.068),.57,grain=(.68,.47,.09))
    box((101,118,-9),(99,138,8.4),pad,1.9,8,rot=(0,0,.21))
    box((0,47,-11.9),(32,126,2.6),black,.68,8)
    box((0,47,-7.2),(34,128,7.3),green,1.73,9)
    box((0,47,-4.1),(33.5,127.6,.76),gold,.24,9)
    box((0,47,-2.67),(32.9,127,2.24),green,.86,8.7)
    box((0,66,-1.36),(20,64,.75),nickel,.22,4)
    for s in (-1,1):
        box((s*11,93,5.8),(2.65,27,16),steel,1.17,1.25)
        disk((s*11.45,98,12.5),5.2,2.5,green,.55,rot=AX)
        disk((s*12.9,98,12.5),3.42,1.2,gold,.3,rot=AX)
        disk((s*13.54,98,12.5),1.53,.32,nickel,.08,rot=AX,n=6)
    disk((0,98,12.5),3.7,23,chrome,.3,rot=AX)
    # Remove the front portion only for the section shot.
    front,section = [],[]
    section_steel = finish("Hardened die steel",(.105,.14,.17),.36,.79,grain=((.42,.03,.06),.22,.005))
    blade_steel = finish("Tempered tool steel",(.24,.275,.31),.29,.86,grain=((.04,.06,1.8),.19,.004))
    lamp((-18,-76,6),(0,0,.4),3.6,49,8.7,(1,.89,.71))
    for parts,y0 in ((front,-9.4),(section,.24)):
        groove = []
        for x in np.linspace(11,-11,281):
            inward = 5.8-abs(x)
            h = 0.
            if -.1<inward<4.6:
                h = min(0.,-.95+.186*(inward-2.07)**2)
            groove.append((x,h))
        parts.append(prism([(-11,-1.6),(11,-1.6)]+groove,9.4-y0,section_steel if parts is section else steel,(0,(9.4+y0)/2,0),rot=AY,b=.064))
        for j in range(11):
            paper = ivory if j<10 else stock("Manila cover",(.77,.595,.337))
            parts.append(box((10,(14+y0-59*(parts is front))/2,.075+.15*j),
                             (89,14-y0+59*(parts is front),.149),paper,.028,.34))
    # Magazine and lever have separate pivots on the common axle.
    mag = node("Feed hinge",(0,98,12.5))
    rail = node("Magazine",(0,-98,-12.5),mag)
    arm = node("Lever hinge",(0,98,12.5))
    cap = node("Palm",(0,-98,-12.5),arm)
    box((0,48,8.2),(16.8,95,1.3),steel,.42,.5,rail)
    box((0,46,11.4),(10.95,90,4.67),nickel,.54,.65,rail)
    for s in (-1,1):
        box((s*8,48,12.28),(1.16,96,8.63),steel,.37,.4,rail)
        box((s*8.59,29,11.58),(.13,38,2.52),nickel,.06,0,rail)
        for j in range(25):
            box((s*8.7,11+j*1.47,11.58),(.12,1.35,1.91),steel,.04,0,rail)
    for j in range(20):
        box((0,.51+.49*j,13.52),(11.95,.46,.33),steel,.063,0,rail)
    front.append(box((0,-.94,12.55),(17.3,1.37,10),chrome,.42,.39,rail))
    front.append(box((0,-1.71,11.46),(8.4,.3,3.65),nickel,.14,0,rail))
    box((0,49,19.11),(18,101,3.34),nickel,1.2,6,cap)
    box((0,47,21.36),(25,115,2.24),gold,.7,10,cap)
    box((0,47,26.82),(26,116,10.36),green,3.8,11,cap)
    box((0,37,31.54),(18.6,92,2.93),walnut,1.32,8.8,cap)
    for s in (-1,1):
        box((s*7.8,94,16.43),(2.21,14,10.68),nickel,.91,.92,cap)
    blade = node("Plunger")
    box((0,0,3.6),(12.02,.46,6.88),blade_steel,.06,0,blade)
    box((0,0,7.4),(13.44,2.55,2.85),nickel,.27,.72,blade)
    foot = node('Ram shoe')
    disk((0,0,1.55),8.34,3.1,black,.78,foot)
    disk((0,0,5.7),8.58,5.69,steel,.78,foot)
    disk((0,0,8.91),7.23,1.2,gold,.32,foot)
    disk((0,0,119),4.31,221,chrome,.55,foot)
    clinch = formed_wire()
    def update(i):
        cut = 39<=i<113
        for obj in front:
            obj.hide_render = cut
        for obj in section:
            obj.hide_render = not cut
        h = float(states['driver'][i])
        mag.rotation_euler.x = 5.5*float(states['jaw'][i])/98
        arm.rotation_euler.x = (13.5-h)/98
        blade.location.z = h*S
        foot.location = at((0,5,33.+(h-13.5)*93/98+65*(1-ease(i,0,11)+ease(i,135,143))))
        clinch(i)
        if cut:
            move = ease(i,39,78)
            view((0,0,4.56-3.65*move),-1.25+2.5*move,2.5,23-6.2*move,13,95)
        elif i<39:
            u = ease(i,0,39)
            view((0,36-24*u,8),58-12*u,27-9*u,174-58*u,6.2)
        else:
            u = ease(i,113,143)
            view((0,6+29*u,6),-37-23*u,12+19*u,71+98*u,7)
    return update


def paperclip():
    maple = finish('Quarter sawn oak',(.419,.224,.098),.42,grain=((3,.23,.41),.22,.03),vein=(63,3.4,6))
    leather = finish("Forest leather",(.023,.073,.066),.48,grain=(.42,.4,.085))
    desktop(-6.1,maple,.32)
    lighting()
    box((56,46,-4.62),(260,147,2.96),leather,.85,9)
    pad_thread = finish("Linen thread",(.49,.33,.16),.69)
    for i in range(87):
        box((-72+2.8*i,-24.67,-3.11),(1.93,.18,.09),pad_thread,.04,.08)
    box((81,13,-1.96),(100,49,2.36),walnut,.39,2)
    # Short polished registration rails leave the lower bow a clear slot.
    for y in (-11,12):
        box((16.9,y,-1.96),(28.2,4.9,2.36),walnut,.38,1.6)
        box((16.9,y,-2.19),(28.26,4.97,.27),gold,.08,1.6)
    box((131.5,13,-.6),(3,45,5),gold,.33,.49)
    pen((-15,17,2.32),2.92,green)
    cards = node("Stationery")
    peach = stock('Apricot',(.97,.538,.255))
    mist = stock('Mist blue',(.145,.446,.522))
    for j,(m,y) in enumerate([(teal,-16),(coral,-14.7),(peach,-13.4),(ivory,-12.1),(mist,-10.8)]):
        box((65,31+y,-.624+j*.312),(130,62,.312),m,.052,1.62,cards)
    for d,w in [(2.08,.136),(2.63,.065)]:
        wire([(d,50,.784),(d,-10.8+d+.84,.784),(d+.84,-10.8+d,.784),(128,-10.8+d,.784)],w/2,gold,cards)
    # Cantilever spring tweezers close over the bight, clear of the moving jaws.
    grip = node("Clip carriage")
    for side in (-1,1):
        outline = [(-110,.72),(-8,.72),(-5,.36),(-2.74,.36),(-2.74,.99),(-8,1.55),(-110,2.26)]
        if side<0:
            outline = [(x,-z) for x,z in reversed(outline)]
        prism(outline,3.32,steel,(0,1.25,0),grip,AY,.116)
        box((-4.1,1.25,side*.445),(2.4,3.13,.167),black,.063,.26,grip)
        for k in range(13):
            box((-12-k*.84,1.25,side*(1.583+.0054*k)),(.35,3.1,.067),nickel,.026,.12,grip)
    body = states['blank'].copy()
    body[:,2] = 0
    silver = finish("Drawn German silver",(.74,.765,.78),.192,.98,grain=((.62,.064,.083),.12,.0024))
    loop = wire(body,.52,silver,grip,True)
    caps = [disk((0,0,0),.519,.15,silver,.06,grip,AX) for _ in range(2)]
    for x,y,a in [(-46,-19,.1),(-69,-4,.06)]:
        copy = node("Spare",(x,y,-2.62),rot=(0,0,a))
        wire(body,.52,gold,copy,True)
    def update(i):
        pts = body.copy()
        pts[:,2] = states['z'][i]
        for point,p in zip(loop.data.splines[0].bezier_points,pts):
            point.co = at(p)
        for cap,p in zip(caps,[pts[0],pts[-1]]):
            cap.location = at(p)
        grip.location.x = float(states['slide'][i])*S
        cards.location.x = float(states['card'][i])*S
        a = ease(i,0,46)
        b = ease(i,52,118)
        c = ease(i,103,143)
        center = float(states['slide'][i])+14
        center += .78*(6-center)*ease(i,79,102)
        view((center*(1-.78*a*(1-b))+3*(1-a),-.25-1.8*b,0),
             -19+12*a-25*b,38-25*a+46*b,62-26*a+15*b+1.8*c,10.,81)
    return update


def field_mesh(name,coords,m,parent=None,flip=False):
    rows,cols = coords.shape[:2]
    d = bpy.data.meshes.new(name)
    d.vertices.add(rows*cols)
    d.vertices.foreach_set("co",(coords*S).astype('f').ravel())
    index = np.arange(rows*cols,dtype='i').reshape(rows,cols)[:-1,:-1].ravel()
    offsets = np.array([0,1,cols+1,cols],dtype='i')
    if flip:
        offsets = offsets[::-1]
    faces = index[:,None]+offsets
    d.loops.add(faces.size)
    d.loops.foreach_set('vertex_index',faces.ravel())
    d.polygons.add(len(index))
    d.polygons.foreach_set('loop_start',np.arange(len(index),dtype='i')*4)
    d.polygons.foreach_set('use_smooth',np.ones(len(index),dtype=bool))
    d.materials.append(m)
    d.update(calc_edges=True)
    return node(name,parent=parent,data=d)


def letterpress():
    paper = finish("Handmade laid paper",(.864,.776,.599),.76,
                   grain=((.43,.18,.27),.54,.055))
    t = paper.node_tree
    bs = t.nodes.get('Principled BSDF')
    attr = t.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = 'Pigment'
    # Absorption in the top fibres. Ink density is a mesh field in paper space.
    absorb = t.nodes.new('ShaderNodeMath')
    absorb.operation = 'POWER'
    absorb.inputs[1].default_value = .59
    t.links.new(attr.outputs['Fac'],absorb.inputs[0])
    mix = t.nodes.new('ShaderNodeMixRGB')
    mix.inputs[1].default_value = (.864,.776,.599,1)
    mix.inputs[2].default_value = (.009,.038,.071,1)
    t.links.new(absorb.outputs[0],mix.inputs[0])
    t.links.new(mix.outputs[0],bs.inputs['Base Color'])
    n = states['paper'].shape[0]
    grid = (np.arange(n)+.5)*40/n-20
    x,y = np.meshgrid(grid,grid)
    xx,yy = np.meshgrid(np.r_[-48,grid,48],np.r_[-34,grid,34])
    # Fade relief only beyond the outer ink bead to keep long perimeter
    # triangles from stretching the fibre-height samples to the page edges.
    taper = np.clip((19.94-np.maximum(np.abs(x),np.abs(y)))/.46,0,1)
    xyz = np.stack((xx,yy,np.pad(states['paper']*taper,1)*.68),axis=-1)
    top = field_mesh('Absorbent fibres',xyz,paper)
    top.data.attributes.new(name="Pigment",type='FLOAT',domain='POINT')
    box((0,0,-.355),(96,68,.37),ivory,.056,.3)
    for s in (-1,1):
        box((0,s*33.96,-.1),(96,.08,.199),ivory,.023)
        box((s*47.96,0,-.1),(.08,68,.199),ivory,.023)
    def update(i):
        values = np.pad(states['ink'][i],1).astype('f')/255
        top.data.attributes['Pigment'].data.foreach_set("value",values.ravel())
        top.data.update()
    return update,x,y


def stamp():
    rosewood = finish("Santos rosewood",(.227,.054,.017),.265,.04,.29,
                      ((.18,.22,1.6),.14,.012),(2.1,6.4,53))
    burgundy = finish("Cordovan",(.148,.026,.018),.463,grain=(.52,.4,.056))
    red = finish('Vulcanized rubber',(.32,.055,.031),.49,grain=(.21,.26,.014))
    stain = finish("Ink-stained relief",(.04,.023,.031),.38,grain=(.12,.22,.012))
    desktop(-5,walnut,.19)
    lighting(-7)
    box((-1,18,-2.77),(127,122,4.46),burgundy,1.52,8,rot=(0,0,.052))
    pen((-54,56,4.88),-.065,ink)
    pad = node("Ink pad",(-99,0,-5),rot=(0,0,-.17))
    box((0,0,4),(52,72,8),nickel,1.52,6,pad)
    box((0,0,8),(49,69,2),gold,.61,5,pad)
    box((0,0,9),(46.5,66.5,2.7),ink,1.,4,pad)
    transfer,x,y = letterpress()
    tool = node("Stamp spindle")
    # Engraved negative spaces recess into the lower rubber disc.
    relief = states['relief'].astype(bool)
    face = states['face'].copy()
    outside = np.hypot(x,y)>19.9
    face[outside] = 1.24
    xyz = np.stack((x,y,face),axis=-1)
    carved = field_mesh("Engraved intaglio",xyz,stain,tool,True)
    carved.data.materials.append(red)
    recess = ~relief[:-1,:-1]
    carved.data.polygons.foreach_set('material_index',recess.astype('i').ravel())
    # Trim away the outer corners of the square contact grid.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(carved.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm,geom=[bm.verts[int(k)] for k in np.flatnonzero(outside)],context='VERTS')
    bm.to_mesh(carved.data)
    bm.free()
    vertices = np.empty(len(carved.data.vertices)*3,dtype='f')
    carved.data.vertices.foreach_get('co',vertices)
    base = vertices.reshape(-1,3)/S
    ix,iy = np.rint((base[:,:2]+20)*len(x)/40-.5).astype('i').T
    # The peripheral rubber follows the local average strain on the outer bead.
    sleeve = lathe([(0.01,1.045),(19.86,1.045),(20.06,1.14),(20.14,1.3),
                    (20.14,1.76),(20.14,2.22),(20.14,2.98),(20.06,3.16),
                    (19.89,3.27),(.01,3.27)],red,parent=tool,n=160)
    rim = np.empty(len(sleeve.data.vertices)*3,dtype='f')
    sleeve.data.vertices.foreach_get('co',rim)
    rim = rim.reshape(-1,160,3)/S
    ring_angle = np.arange(160)*2*pi/160
    ring_x = np.rint((19.12*np.cos(ring_angle)+20)*64/40-.5).astype(int)
    ring_y = np.rint((19.12*np.sin(ring_angle)+20)*64/40-.5).astype(int)
    disk((0,0,3.82),20.33,1.41,black,.28,tool,n=160)
    disk((0,0,4.86),21.35,1.05,gold,.33,tool,n=160)
    disk((0,0,9.5),22,8.85,walnut,1.58,tool,n=160)
    disk((0,0,7.5),22.034,.31,gold,.09,tool,n=160)
    disk((0,0,11.2),22.034,.56,gold,.14,tool,n=160)
    disk((0,0,14.2),16.6,1.96,gold,.67,tool)
    disk((0,0,15.43),12.77,1.98,nickel,.65,tool)
    # Cubic interpolation of the turned handle profile.
    profile = np.array([(10.1,15),(11.1,16.45),(11.2,18.3),(10.8,18.96),
                        (8.37,20.4),(7.7,22),(7.11,28),(7.79,34),(9.6,38),(14.7,44),
                        (16.15,49),(15.96,52.6),(14.28,56.7),(10.7,59.8),
                        (6,61.46),(2,61.98),(.01,62)])
    ctrl = np.vstack([profile[0],profile,profile[-1]])
    smooth = []
    for a,b,c,d in zip(ctrl,ctrl[1:],ctrl[2:],ctrl[3:]):
        smooth += [.5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*(b-c)+d-a)*u**3)
                   for u in np.arange(8)/8]
    lathe(smooth,rosewood,parent=tool)
    for z,r,w in [(17.2,11.36,1.15),(22.1,7.96,.56),(52.1,16.23,.5)]:
        disk((0,0,z),r,w,gold,.18,tool,n=128)
    disk((0,0,62.25),7.32,2.84,gold,.74,tool)
    disk((0,0,65),5.68,4.5,nickel,.72,tool)
    disk((0,0,149),3.12,166,steel,.4,tool)
    def update(i):
        transfer(i)
        h,sx,sy = states['drive'][i]
        # After full detachment the pneumatic carriage parks behind the card.
        travel = float(states['park'][i]) if 'park' in states else 64*ease(i,97,134)
        tool.location = at((0,travel,float(h)))
        tool.rotation_euler = (float(sy),-float(sx),0)
        v = base.copy()
        displacement = states['backing'][i,iy//8,ix//8]
        if 'compression' in states:
            displacement = (states['compression'][i,iy,ix].astype('f')-16.)/200.
        v[:,2] += displacement
        strain = states['backing'][i,ring_y,ring_x]
        strain = (np.roll(strain,1)+2*strain+np.roll(strain,-1))/4
        deform = rim.copy()
        t = np.clip((rim[:,:,2]-1.045)/2.225,0,1)
        deform[:,:,2] += .44*strain*(1-t)
        deform[:,:,:2] *= (1+.038*strain*np.sin(np.pi*t))[:,:,None]
        sleeve.data.vertices.foreach_set("co",(deform*S).astype('f').ravel())
        sleeve.data.update()
        carved.data.vertices.foreach_set('co',(v*S).astype('f').ravel())
        carved.data.update()
        close = ease(i,3,52)
        reveal = ease(i,91,138)
        view((0,-10*close*(1-reveal),(1-close)*35+close*(1-reveal)*6),
             22-27*close+6*reveal,23-16*close+68*reveal,
             109-53*close-3*reveal,9,75)
    return update


def configure(width,samples):
    global cam
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'OPTIX'
    pref.get_devices()
    devices = []
    for device in pref.devices:
        device.use = device.type=='OPTIX'
        if device.use:
            devices.append(device.name)
    if not devices:
        raise RuntimeError("OptiX GPU required")
    cycles = scene.cycles
    cycles.device = 'GPU'
    cycles.samples = samples
    cycles.use_denoising = True
    cycles.denoiser = 'OPTIX'
    cycles.max_bounces = 4
    cycles.diffuse_bounces = 2
    cycles.glossy_bounces = 3
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.sample_clamp_indirect = 4.5
    cycles.seed = 7241
    scene.render.use_persistent_data = True
    scene.render.resolution_x = scene.render.resolution_y = width
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.compression = 10
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = -.08
    scene.world = bpy.data.worlds.new('Daylight')
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes.get('Background')
    sky.inputs['Color'].default_value = (.52,.655,.86,1)
    sky.inputs['Strength'].default_value = .39
    cam = node('Macro',data=bpy.data.cameras.new("Prime"))
    cam.data.sensor_width = 36
    cam.data.dof.use_dof = True
    scene.camera = cam
    return scene,devices


def main():
    global states
    name,path,start,end,w,s = sys.argv[sys.argv.index('--')+1:]
    out = Path(path)
    frames = out/'frames'
    frames.mkdir(exist_ok=True)
    stills = os.environ.get('STILLS','').strip()
    indices = [int(a) for a in stills.split(',') if a.strip()] if stills else list(range(int(start),int(end)))
    assert indices and min(indices)>=0 and max(indices)<144
    with np.load(out/'state.npz',allow_pickle=False) as data:
        states = dict(data)
    scene,devices = configure(int(w),int(s))
    materials()
    update = dict(stapler=stapler,paperclip=paperclip,stamp=stamp)[name]()
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta = dict(scene=name,devices=devices,engine="Cycles OptiX",denoiser='OPTIX',
                blender=bpy.app.version_string,resolution=[int(w),int(w)],width=int(w),
                samples=int(s),render_sha256=digest,sha256=digest)
    (out/'render_meta.json').write_text(json.dumps(meta,indent=2))
    for i in indices:
        update(i)
        bpy.context.view_layer.update()
        scene.render.filepath = str(frames/f'{i:04d}.png')
        bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    main()

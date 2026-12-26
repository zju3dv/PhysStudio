"""Macro cinematography for the three fitting experiments. CAD units in mm."""
import hashlib
import json
import math
import os
import sys
from math import cos, sin, pi
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from mathutils import Vector

TAU = 2*pi
RX = (pi/2,0,0)
RY = (0,pi/2,0)


def world(v):
    return Vector(v)*S


def obj(name,p=(0,0,0),parent=None,rot=(0,0,0),data=None):
    a = bpy.data.objects.new(name,data)
    sc.collection.objects.link(a)
    a.parent = parent
    a.location = world(p)
    a.rotation_euler = rot
    return a


def finish(name,color,rough=.32,metal=0.,coat=0.,grain=None,trans=0.,clear=0.,pearl=0.):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    b = t.nodes.get('Principled BSDF')
    for key,value in [('Base Color',(*color,1)),('Roughness',rough),('Metallic',metal),
                      ('Coat Weight',coat),('Coat Roughness',.14),('IOR',1.455),
                      ('Transmission Weight',trans),('Sheen Weight',pearl)]:
        b.inputs[key].default_value = value
    if grain:
        size,height,spread = grain
        coord = t.nodes.new('ShaderNodeTexCoord')
        tex = t.nodes.new('ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = 1/(S*size)
        tex.inputs['Detail'].default_value = 2.
        t.links.new(coord.outputs['Object'],tex.inputs['Vector'])
        bump = t.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = height*S
        bump.inputs['Strength'].default_value = .26
        t.links.new(tex.outputs['Fac'],bump.inputs['Height'])
        t.links.new(bump.outputs['Normal'],b.inputs['Normal'])
        ramp = t.nodes.new('ShaderNodeMapRange')
        ramp.inputs['To Min'].default_value = rough-spread
        ramp.inputs['To Max'].default_value = rough+spread
        t.links.new(tex.outputs['Fac'],ramp.inputs[0])
        t.links.new(ramp.outputs[0],b.inputs['Roughness'])
    if clear:
        mix = t.nodes.new('ShaderNodeMixShader')
        mix.inputs[0].default_value = clear
        tr = t.nodes.new('ShaderNodeBsdfTransparent')
        tr.inputs[0].default_value = (.78,.97,.98,1)
        t.links.new(b.outputs[0],mix.inputs[1])
        t.links.new(tr.outputs[0],mix.inputs[2])
        t.links.new(mix.outputs[0],t.nodes['Material Output'].inputs[0])
    return m


def geometry(name,points,faces,mat,p=(0,0,0),par=None,rot=(0,0,0),bev=0,smooth=False):
    d = bpy.data.meshes.new(name)
    d.from_pydata((np.asarray(points).reshape(-1,3)*S).tolist(),[],faces)
    d.update()
    a = obj(name,p,par,rot,d)
    d.materials.append(mat)
    if smooth:
        d.polygons.foreach_set('use_smooth',np.ones(len(d.polygons),dtype=bool))
    if bev:
        mod = a.modifiers.new("Machined radius","BEVEL")
        mod.width = bev*S
        mod.segments = 4
        mod.harden_normals = True
        a.modifiers.new("Weighted","WEIGHTED_NORMAL")
    return a


def loop(w,h,r,n=12):
    if r<=0:
        return [(w/2,h/2),(-w/2,h/2),(-w/2,-h/2),(w/2,-h/2)]
    return [((w/2-r)*sx+r*cos(a),(h/2-r)*sy+r*sin(a))
            for k,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1)))
            for a in np.linspace(k*pi/2,(k+1)*pi/2,n+1)]


def prism(outline,p,h,mat,b=0,par=None,rot=(0,0,0)):
    n = len(outline)
    points = [(x,y,z) for z in (-h/2,h/2) for x,y in outline]
    faces = [tuple(reversed(range(n))),tuple(range(n,2*n))]
    faces += [(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    a = geometry(mat.name,points,faces,mat,p,par,rot,b)
    if n>12:
        for face in list(a.data.polygons)[2:]:
            face.use_smooth = True
    return a


def block(p,d,m,b=0,r=0,par=None,rot=(0,0,0)):
    return prism(loop(*d[:2],r),p,d[2],m,b,par,rot)


def disc(p,r,h,m,b=0,par=None,rot=(0,0,0),n=80):
    return prism([(r*cos(i*TAU/n),r*sin(i*TAU/n)) for i in range(n)],p,h,m,b,par,rot)


def grid_faces(n,k,wrap=True):
    return [(i*k+j,((i+1)%n)*k+j,((i+1)%n)*k+(j+1)%k,i*k+(j+1)%k)
            for i in range(n) for j in range(k if wrap else k-1)]


def turned(profile,mat,p=(0,0,0),par=None,rot=(0,0,0),n=144,closed=True):
    # Outer skin ascends, inner wall descends.
    points = [(r*cos(a),r*sin(a),z) for a in np.arange(n)*TAU/n for r,z in profile]
    return geometry(mat.name,points,grid_faces(n,len(profile),closed),mat,p,par,rot,smooth=True)


def piping(p,r,t,m,par=None,rot=(0,0,0),n=96):
    return turned([(r+t*cos(a),t*sin(a)) for a in np.arange(12)*TAU/12],m,p,par,rot,n)


def bezel(outer,inner,h,p,m,b,par=None):
    assert len(outer)==len(inner)
    pts = [[(*v,-h/2),(*v,h/2),(*u,h/2),(*u,-h/2)] for v,u in zip(outer,inner)]
    return geometry(m.name,pts,grid_faces(len(outer),4),m,p,par,bev=b)


def socket(p,r,par=None):
    x,y,z = p
    disc((x,y,z),r,.23*r,gun,.08*r,par)
    disc((x,y,z+.114*r),.49*r,.018*r,ink,0,par,n=6)
    piping((x,y,z+.112*r),r*.78,.019*r,al,par,n=36)


def deformable(data,m,mode):
    # Sweep a rounded thickness along each deformed material meridian.
    u = data['axis'][:,None,:]
    up = np.array([0.,0.,1.])
    radius = float(data['skin'])
    def coords(i):
        p = data['xyz'][i].astype(float)
        if mode == 2:
            a = np.arange(32)[None,:,None]*TAU/32
            return p+radius*(np.cos(a)*u+np.sin(a)*up)
        tangent = np.gradient(p,axis=1)
        tangent /= np.maximum(1e-7,np.linalg.norm(tangent,axis=2,keepdims=True))
        normal = u*tangent[:,:,2:3]-up*np.sum(tangent*u,axis=2,keepdims=True)
        a = np.arange(1,8)[None,:,None]*pi/8
        # Following the meridian with +normal produces an outward face.
        return np.concatenate((p+normal*radius,
            p[:, -1:]+radius*(np.cos(a)*normal[:,-1:]+np.sin(a)*tangent[:,-1:]),
            (p-normal*radius)[:,::-1],
            p[:, :1]-radius*(np.cos(a)*normal[:,:1]+np.sin(a)*tangent[:,:1])),axis=1)
    q = coords(0)
    shell = geometry("Elastic molding",q,grid_faces(*q.shape[:2]),m,smooth=True)
    sub = shell.modifiers.new('Mold polish','SUBSURF')
    sub.levels = sub.render_levels = 1
    def update(i):
        shell.data.vertices.foreach_set('co',np.ascontiguousarray(coords(i)*S,dtype='f').ravel())
        shell.data.update()
    return update


def light(place,target,wh,power,c):
    d = bpy.data.lights.new('Strip diffuser','AREA')
    d.shape = 'RECTANGLE'
    d.size,d.size_y = np.array(wh)*S
    d.energy = power
    d.color = c
    a = obj('Strip diffuser',place,data=d)
    a.rotation_euler = (world(target)-a.location).to_track_quat('-Z','Y').to_euler()


def view(look,az,el,span,f,focus=0):
    direction = Vector((sin(az)*cos(el),-cos(az)*cos(el),sin(el)))
    dist = span*cam.data.lens/36
    cam.location = world(look)+direction*dist*S
    cam.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
    cam.data.dof.focus_distance = S*(dist-focus)
    cam.data.dof.aperture_fstop = f


def smooth(t,a,b):
    t = max(0,min(1,(t-a)/(b-a)))
    return t*t*(3-2*t)


def phone(data):
    teal = finish("Glacier silicone",(.038,.345,.38),.247,0,.25,(.56,.004,.07),.32,.47)
    edge = finish("Deep teal overmold",(.018,.174,.205),.264,0,.22,(.42,.006,.07),.17)
    pale = finish("Satin titanium",(.48,.54,.52),.34,.55,.15,(.48,.003,.12))
    glass = finish("Sapphire",(.005,.011,.022),.082,.37,.6)
    lens = finish("AR coating",(.017,.045,.11),.125,.61,.5)
    pad = finish("Slate leather",(.092,.127,.163),.55,grain=(1.35,.13,.13))
    thread = finish("Flax",(.39,.32,.22),.64)
    block((0,0,-24),(1100,1100,14),gun,2)
    block((0,0,-15),(282,208,4),pad,1.55,15)
    for side in [-1,1]:
        for x in range(-117,118,5):
            block((x,side*98,-12.95),(3.45,.42,.23),thread,.1)
    block((0,0,-8),(155,75,9.8),gun,1.2,12)
    block((0,0,-1.56),(132,53,3.12),ink,.67,8)
    # Profile follows the same corner normals as the contact grid.
    o,u = data['origin'],data['axis']
    q = np.array([o+u*r+[0,0,z] for r,z in data['profile'][1:-1]]).transpose(1,0,2)
    geometry("Sandblasted rail",q,grid_faces(*q.shape[:2],False),pale,smooth=True)
    block((0,0,.33),(150.1,70.1,.66),glass,.26,10)
    block((0,0,7.91),(145.2,65.2,.58),pale,.19,7.6)
    for x in [-57,56]:
        block((x,-35.97,3.76),(1.35,.075,5.7),ink,.03)
    for x,w in [(-32,12),(-17,12),(18,19)]:
        block((x,-35.86,4.1),(w,.72,2.42),gun,.28,.35)
    block((75.97,0,3.7),(3.3,10.7,.12),ink,.05,1.54,rot=RY)
    for side in [-1,1]:
        for y in range(9,23,2):
            disc((76,side*y,3.65),.64,.08,ink,.028,rot=RY,n=24)
    cx,cy = -51,-11
    block((cx,cy,9.08),(37,37,2.0),pale,.82,7)
    for dx,dy in [(-8,-8),(-8,8),(7,0)]:
        x,y = cx+dx,cy+dy
        for r,z,h,m,b in [(7.71,10.86,1.76,gun,.29),(7.42,11.57,1.1,al,.17),
                          (6.99,12.09,.33,glass,.135),(4.86,12.245,.074,lens,.03),
                          (3.55,12.281,.04,glass,.016),(2.0,12.304,.02,lens,.008)]:
            disc((x,y,z),r,h,m,b)
        for r in [4.13,4.41,5.22,6.6]:
            piping((x,y,12.269),r,.036,gun)
    for dy,m,r in [(-11.5,ivory,2.8),(11.5,glass,3.14)]:
        disc((cx+8.5,cy+dy,10.12),r,.23,m,.09)
        piping((cx+8.5,cy+dy,10.2),r,.12,al)
    for r in np.arange(.42,2.6,.37):
        piping((cx+8.5,cy-11.5,10.235),r,.037,pale,n=44)
    disc((cx+14,cy+8.6,10.1),.76,.12,ink,.05)
    plate = obj("Reinforced back")
    cut = [(cx+x,cy+y) for x,y in loop(39.2,39.2,7.78,20)]
    # The corner of the raised island clears the rounded case opening.
    bezel(loop(144.84,64.84,7.42,20),cut,1.72,(0,0,0),teal,.15,plate)
    bezel(loop(41.46,41.46,8.91,20),loop(39.2,39.2,7.78,20),1.15,(cx,cy,1.3),edge,.24,plate)
    # Vacuum heads on a cantilever that exits at the rear of the table.
    for x in [-55,55]:
        disc((x,21,1.72),6.8,1.73,ink,.61,plate)
        disc((x,21,3.55),5.7,2.12,gun,.47,plate)
        disc((x,21,6.45),3.4,4.2,al,.28,plate)
        block((x,86,10.8),(10,140,5.3),gun,1.1,3,plate)
        block((x,91,13.47),(2.8,126,.19),al,.07,1,plate)
        socket((x,21,13.45),2.6,plate)
    wall = deformable(data,teal,0)
    keys = []
    for x,w in [(-32,12),(-17,12),(18,19)]:
        a = obj('Button boot')
        block((0,0,0),(w+1,2.96,1.04),edge,.48,1.4,a,RX)
        block((0,-.52,0),(w-.3,1.77,.22),teal,.095,.83,a,RX)
        keys.append((a,np.argmin(np.linalg.norm(o-[x,-36,0],axis=1)),x))
    light((-107,-107,210),(0,0,6),(186,111),87,(1,.889,.76))
    light((29,97,103),(0,0,10),(220,26),59,(.76,.91,1))
    light((115,-68,35),(0,0,4),(26,99),22,(.9,.97,1))
    def update(i):
        t=i/143
        wall(i)
        z,slope,_ = data['drive'][i]
        plate.location = world((0,0,z))
        plate.rotation_euler.y = -math.atan(slope)
        for a,j,x in keys:
            p = data['xyz'][i,j,6:8].mean(0)
            a.location = world((x,p[1]-.99,p[2]))
            a.rotation_euler.y = -math.atan(slope)
        press = smooth(t,.12,.7)-smooth(t,.84,1)
        view((9+28*press,-5-12*press,11-6*t),.68-.2*t,.61-.29*press+.12*t,
             199-61*press,5.8,12+7*press)
    return update


def arc(ri,ro,h,z,center,angle,m,b,par):
    a = np.linspace(center-angle/2,center+angle/2,58)
    return prism([(r*cos(t),r*sin(t)) for r,seq in [(ro,a),(ri,a[::-1])] for t in seq],
                 (0,0,z),h,m,b,par)


def earbud(data):
    nacre = finish("Opal liquid silicone",(.805,.761,.656),.33,0,.18,(.078,.0013,.065),.24,.075,.21)
    lacquer = finish("Midnight ceramic",(.026,.047,.079),.194,.26,.56,(.122,.0007,.04))
    copper = finish("Champagne PVD",(.69,.383,.179),.236,.86,.24)
    clay = finish("Terracotta worktop",(.325,.133,.079),.54,grain=(.26,.023,.19))
    suede = finish("Cork insert",(.505,.314,.185),.64,grain=(.168,.026,.16))
    block((0,0,-17),(820,820,8),clay,1)
    # Rear rail and workcell behind the focusing plane.
    block((0,87,18),(340,5,90),ivory,1)
    block((0,81,-6),(300,5,13.9),gun,.65)
    block((0,78,-1.5),(300,1,0.7),copper,.17)
    for x in (-42,29):
        block((x,75,18),(9,7,80),al,.48)
        block((x,71.5,18),(3.7,1,80),ink,.35)
    block((0,0,-11.69),(57,40,2.62),suede,.64,6)
    block((1.4,0,-9.33),(26,19,2.21),copper,.51,7)
    block((1.4,0,-8.14),(25.4,18.4,1.04),ink,.42,6.9)
    # Asymmetric, deeply rounded acoustic chamber.
    sections = [(1,-8.5),(4,-8.29),(5.82,-7.77),(6.98,-6.92),(7.65,-5.9),
                (7.9,-4.77),(7.87,-3.82),(7.61,-2.98),(7.17,-2.23),(6.5,-1.61),
                (5.61,-1.03),(4.32,-.51),(3.6,-.28),(2.91,-.16),(2.33,-.14)]
    def housing(z,r,a):
        return 1.53*(-z/5)**.63+1.13*r*cos(a),r*sin(a),z
    pts = [housing(z,r,a) for a in np.arange(144)*TAU/144 for r,z in sections]
    geometry('Acoustic capsule',pts,grid_faces(144,len(sections),False),lacquer,smooth=True)
    for z,r,w,m in [(-4.47,7.91,.055,ink),(-4.36,7.916,.026,copper)]:
        seam = [(1.425+1.13*(r+w*cos(b))*cos(a),(r+w*cos(b))*sin(a),z+w*sin(b))
                for a in np.arange(144)*TAU/144 for b in np.arange(8)*TAU/8]
        geometry('Housing split',seam,grid_faces(144,8),m,smooth=True)
    stem = obj("Microphone boom",(6,0,-5.56),rot=(0,.055,-.15))
    block((7,0,0),(20,5.04,4.98),lacquer,1.55,2.35,stem)
    for x in [12,14.45]:
        disc((x,-2.501,.06),.67,.114,copper,.045,stem,RX)
        piping((x,-2.533,.06),.696,.045,ink,stem,RX)
    for x in (9.7,10.1,10.5):
        disc((x,-2.524,.11),.115,.021,ink,0,stem,RX,n=20)
    block((16.73,0,0),(.21,3.21,2.46),copper,.094,.103,stem)
    # Recessed equalization vent and a wire mesh, tangent to the front cheek.
    vent = obj('Pressure port',(.4,-7.543,-3.01),rot=(1.23,0,-.105))
    block((0,0,0),(4.26,1.58,.32),gun,.15,.76,vent)
    block((0,0,.16),(3.99,1.34,.088),ink,.038,.65,vent)
    for j in range(-7,8):
        block((.225*j,0,.21),(.057,1.04,.047),al,.02,0,vent)
    # Retaining bead and hollow sound tube with woven screen.
    prof = data['profile'].copy()
    prof[0,1] = -.25
    turned([*prof,[1.77,4.97],[1.77,4.53],[1.82,-.25]],gun)
    for z,r in [(1.08,2.48),(1.26,2.48),(3.45,3.24)]:
        piping((0,0,z),r,.018,al)
    disc((0,0,4.56),1.8,.12,ink,.04)
    for axis in range(2):
        for j in range(-10,11):
            x = j*.158
            length = 2*math.sqrt(1.78**2-x*x)
            disc((x,0,4.719) if axis==0 else (0,x,4.675),.027,length,al if axis else gun,
                 rot=RY if axis else RX,n=8)
    piping((0,0,4.966),1.91,.081,copper)
    tip = deformable(data,nacre,1)
    tool = obj("Split pressing fork")
    for side in (-1,1):
        angle = pi if side < 0 else 0
        arc(2.66,4.24,.46,.23,angle,1.85,ivory,.078,tool)
        arc(2.73,4.16,.65,.766,angle,1.82,copper,.1,tool)
        block((side*3.47,9.6,1.47),(1.36,20.59,.79),gun,.18,.47,tool)
        block((side*3.47,13.22,1.868),(.27,25,.02),copper,.008,0,tool)
        socket((side*3.47,.14,1.88),.415,tool)
    block((0,27,1.62),(10,20,1.91),gun,.41,1.4,tool)
    disc((0,24,3.2),3.88,1.48,gun,.3,tool)
    disc((0,24,4.08),3.54,.38,copper,.07,tool)
    disc((0,24,35.6),2.65,63.,al,.15,tool)
    light((-16,-19,24),(0,0,0),(17,19),69,(1,.862,.727))
    light((17,-12,6),(0,0,2),(4.5,21),27,(.724,.89,1))
    light((-2,12,17),(0,0,2),(16,5),52,(1,.935,.852))
    def update(i):
        t = i/143
        tip(i)
        z,k,_ = data['drive'][i]
        tool.location = world((0,0,z))
        tool.rotation_euler.y = -math.atan(k)
        closer = smooth(t,0,.43)-smooth(t,.67,.98)
        top = smooth(t,.56,1)
        view((1.8-1.7*closer,0,2.25+2.6*closer-1.7*top),
             -.41+.67*t,.265-.15*closer+.724*top,
             31.4-11.8*closer-4*top,4.65,1.8+2.3*closer+1.33*top)
    return update


def oring(data):
    rubber = finish("Vermilion FKM",(.515,.039,.012),.414,0,.063,(.125,.0065,.098),pearl=.087)
    nickel = finish("Turned nickel steel",(.54,.587,.615),.233,.95,.065,(.19,.0014,.084))
    bronze = finish("Phosphor bronze",(.645,.343,.103),.289,.86,grain=(.22,.002,.073))
    enamel = finish("Workshop enamel",(.018,.096,.103),.387,.36,.19,(.56,.042,.158))
    iron = finish("Cast iron",(.078,.089,.093),.39,.724,grain=(.4,.028,.142))
    block((0,0,-30),(800,800,12),iron,1.2)
    for x in range(-4,5):
        block((x*26,0,-21),(22,300,6),enamel,.54)
        block((x*26,0,-18.09),(20.7,300,.37),iron,.17)
    block((0,0,-15.9),(65,55,4),enamel,.82,6)
    for x in (-25,25):
        for y in (-20,20):
            disc((x,y,-13.79),4,.38,al,.11)
            disc((x,y,-12.56),3.1,2.32,gun,.27)
            socket((x,y,-11.43),2.65)
    disc((0,0,-12),20,4,gun,.48)
    disc((0,0,-9.82),18.85,1,bronze,.21)
    disc((0,0,-9.05),18.94,.63,gun,.21)
    disc((0,0,-7.07),15.4,3.37,nickel,.36)
    disc((0,0,-5.32),13.65,.44,gun,.18)
    for j in range(18):
        a = j*TAU/18
        disc((17.19*cos(a),17.19*sin(a),-8.73),.89,.06,ink,.025,n=24)
    # Tiny edge breaks preserve long machined flats under smooth shading.
    prof = np.array([*data['profile'][1:],(4.98,18.94),(4.53,18.57),(4.4,18.34),
                     (4.4,-6),(11.6,-6)])
    detailed = []
    for j,p in enumerate(prof):
        for neighbor in (prof[j-1],prof[(j+1)%len(prof)]):
            v = neighbor-p
            detailed.append(p+v*min(.18,.042/np.linalg.norm(v)))
    turned(detailed,nickel,n=192)
    disc((0,0,-4),4.44,1,ink)
    for r in (5.15,5.24,6.24,6.42):
        piping((0,0,18.939),r,.012,gun,n=144)
    for j in range(19):
        piping((0,0,18.1-.55*j),4.39,.116,gun)
    for z in [-4.61,-4.37,4.18,4.34,8.75,8.99]:
        piping((0,0,z),11.601,.018,gun,n=144)
    for j in range(25):
        z = 10.1+j*.319
        r = 11.45-(z-9.84)*3.98/8.61
        piping((0,0,z),r,.009,al,n=144)
    seal = deformable(data,rubber,2)
    tool = obj("Guided split bushing")
    # The thin continuous contact land is supported by three open webs.
    turned([(12.64,0),(12.72,.08),(12.72,.46),(12.63,.53),(11.91,.53),
            (11.82,.44),(11.82,.045),(11.865,0)],bronze,par=tool)
    for a in [0,pi/2,pi]:
        arc(11.91,14.02,1.37,1.189,a,.65,bronze,.16,tool)
        arc(12.25,13.98,2.33,2.94,a,.51,gun,.17,tool)
        x,y = 13.19*cos(a),13.19*sin(a)
        disc((x,y,4.54),1.69,1.16,bronze,.14,tool)
        disc((x,y,32),1.168,54,al,.13,tool)
    light((-36,-46,54),(0,0,4),(32,66),80,(1,.907,.804))
    light((43,-5,22),(0,0,4),(11,48),47,(.733,.86,1))
    light((-21,29,36),(0,0,6),(44,11),65,(.86,.954,1))
    light((4,-38,12),(0,0,4),(9,39),12,(1,.79,.571))
    def update(i):
        t = i/143
        seal(i)
        z,k,_ = data['drive'][i]
        tool.location = world((0,0,z))
        tool.rotation_euler.y = -math.atan(k)
        close = smooth(t,.2,.644)-smooth(t,.814,1)
        down = smooth(t,.03,.81)
        view((0,-1-3*close,7.38-7.78*down),.36-.57*t,
             .444-.237*close-.065*down,45-10.6*close,5.75,5.1+1.46*close)
    return update


def configure(scene,width,samples):
    global sc,cam,S,al,gun,ink,ivory
    S = 2.0 / {'casefit':180,'earbud':27,'oring':44}[scene]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'OPTIX'
    pref.get_devices()
    for device in pref.devices:
        device.use = device.type=='OPTIX'
    names = [d.name for d in pref.devices if d.type=='OPTIX' and d.use]
    if not names:
        raise RuntimeError('No OptiX device')
    c = sc.cycles
    c.device = 'GPU'
    c.samples = samples
    c.seed = 319
    c.use_denoising = True
    c.denoiser = 'OPTIX'
    c.max_bounces = 5
    c.diffuse_bounces = 2
    c.glossy_bounces = 3
    c.transmission_bounces = 4
    c.transparent_max_bounces = 6
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4
    c.adaptive_threshold = .035
    sc.render.use_persistent_data = True
    sc.render.resolution_x = sc.render.resolution_y = width
    sc.render.resolution_percentage = 100
    sc.render.fps = 24
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '8'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.image_settings.compression = 10
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = .16
    sc.world = bpy.data.worlds.new('Daylight fill')
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes['Background']
    bg.inputs[0].default_value = (.55,.63,.76,1)
    bg.inputs[1].default_value = .37
    cam = obj('Macro',data=bpy.data.cameras.new("Macro"))
    sc.camera = cam
    cam.data.lens = 71
    cam.data.clip_start = .012
    cam.data.sensor_width = 36
    cam.data.dof.use_dof = True
    al = finish('Polished aluminum',(.592,.624,.654),.199,.91,grain=(.005/S,.00004/S,.059))
    gun = finish('Black chrome',(.083,.107,.139),.278,.78,.09,grain=(.008/S,.00008/S,.107))
    ink = finish('Carbon',(.009,.012,.017),.399)
    ivory = finish('Porcelain',(.839,.826,.763),.36,.05,.23)
    return names


def main():
    scene,path,start,end,width,samples = sys.argv[sys.argv.index('--')+1:]
    width,samples = int(width),int(samples)
    folder = Path(path)
    frames = folder/'frames'
    frames.mkdir(exist_ok=True)
    selection = os.environ.get('STILLS','').strip()
    indices = [int(s) for s in selection.split(',') if s.strip()] if selection else range(int(start),int(end))
    assert indices and min(indices)>=0 and max(indices)<144
    with np.load(folder/'state.npz',allow_pickle=False) as archive:
        data = dict(archive)
    assert np.isfinite(data['xyz']).all() and data['xyz'].shape[0]==144
    devices = configure(scene,width,samples)
    update = dict(casefit=phone,earbud=earbud,oring=oring)[scene](data)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta = dict(scene=scene,blender=bpy.app.version_string,devices=devices,engine='Cycles OptiX',
                denoiser='OptiX',resolution=[width,width],width=width,samples=samples,
                render_sha256=digest,sha256=digest,seed=319)
    tmp = folder/f'.render_meta_{os.getpid()}_{indices[0]}.json'
    tmp.write_text(json.dumps(meta,indent=2)+'\n')
    tmp.replace(folder/'render_meta.json')
    for i in indices:
        update(i)
        bpy.context.view_layer.update()
        sc.render.filepath = str(frames/f'{i:04d}.png')
        bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()

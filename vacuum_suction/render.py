"""Cycles product shots from archived states. Geometry dimensions in millimeters."""
import os
import sys
import json
import hashlib
import math
from math import pi, sin, cos
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

S = .01
X = (0,pi/2,0)
Y = (pi/2,0,0)
SEED = 318
rng = np.random.default_rng(SEED)

def xyz(p):
    return Vector(p)*S

def node(name,p=(0,0,0),parent=None,rot=(0,0,0),data=None):
    obj=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.parent=parent
    obj.location=xyz(p)
    obj.rotation_euler=rot
    if data is None:
        obj.empty_display_size=.02
    return obj

def mat(name,c,rough=.3,metal=0.,coat=0.,trans=0.,grain=None):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    tree=m.node_tree
    bs=tree.nodes.get("Principled BSDF")
    for key,value in [('Base Color',(*c,1)),('Roughness',rough),('Metallic',metal),
                      ('Coat Weight',coat),('Coat Roughness',.14),('Transmission Weight',trans)]:
        bs.inputs[key].default_value=value
    if grain:
        scale,strength,depth=grain
        noise=tree.nodes.new("ShaderNodeTexNoise")
        tex=tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(tex.outputs['Object'],noise.inputs['Vector'])
        noise.inputs['Scale'].default_value=100/scale
        noise.inputs['Detail'].default_value=2.
        bump=tree.nodes.new("ShaderNodeBump")
        bump.inputs['Strength'].default_value=strength
        bump.inputs['Distance'].default_value=depth*S
        tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    return m

def mesh(name,verts,faces,m,p,parent,rot,bevel=0,smooth=False):
    data=bpy.data.meshes.new(name)
    data.from_pydata((np.asarray(verts)*S).tolist(),[],faces)
    data.update()
    o=node(name,p,parent,rot,data)
    data.materials.append(m)
    if smooth:
        for f in data.polygons:
            f.use_smooth=True
    if bevel:
        mod=o.modifiers.new("Edge break","BEVEL")
        mod.width=bevel*S
        mod.segments=4
        mod.harden_normals=True
        o.modifiers.new("Face normals","WEIGHTED_NORMAL")
    return o

def solid(name,outline,h,m,p,parent,rot,b):
    n=len(outline)
    vs=[(x,y,z) for z in (-h/2,h/2) for x,y in outline]
    fs=[list(reversed(range(n))),list(range(n,n*2))]
    fs.extend((j,(j+1)%n,(j+1)%n+n,j+n) for j in range(n))
    return mesh(name,vs,fs,m,p,parent,rot,b)

def box(p,d,m,b=0,parent=None,rot=(0,0,0),radius=0):
    a,w,h=np.array(d)*.5
    corners=[(1,1),(-1,1),(-1,-1),(1,-1)]
    outline=[(x*a,y*w) for x,y in corners]
    if radius:
        outline=[]
        for j,(x,y) in enumerate(corners):
            for phi in np.linspace(j*pi/2,(j+1)*pi/2,17):
                outline.append(((a-radius)*x+radius*cos(phi),(w-radius)*y+radius*sin(phi)))
    return solid("Housing",outline,2*h,m,p,parent,rot,b)

def cyl(p,r,h,m,parent=None,rot=(0,0,0),b=0,n=64):
    outline=[(r*cos(2*pi*i/n),r*sin(2*pi*i/n)) for i in range(n)]
    o=solid("Turned",outline,h,m,p,parent,rot,b)
    if n>12:
        for f in list(o.data.polygons)[2:]:
            f.use_smooth=True
    return o

def line(points,r,m,parent=None,soft=False):
    data=bpy.data.curves.new('Bent tube','CURVE')
    data.dimensions='3D'
    data.resolution_u=10
    data.bevel_depth=r*S
    data.bevel_resolution=4
    data.use_fill_caps=True
    path=data.splines.new('BEZIER' if soft else 'POLY')
    if soft:
        path.bezier_points.add(len(points)-1)
        for v,p in zip(path.bezier_points,points):
            v.co=xyz(p)
            v.handle_left_type='AUTO'
            v.handle_right_type='AUTO'
    else:
        path.points.add(len(points)-1)
        for v,p in zip(path.points,points):
            v.co=(*xyz(p),1)
    data.materials.append(m)
    return node('Tube',parent=parent,data=data)

def spun(name,p,profile,m,parent=None,rot=(0,0,0),n=96):
    pts=[(r*cos(i*2*pi/n),r*sin(i*2*pi/n),z) for r,z in profile for i in range(n)]
    faces=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
           for j in range(len(profile)-1) for i in range(n)]
    return mesh(name,pts,faces,m,p,parent,rot,smooth=True)

def lamp(p,target,watts,w,h,color):
    data=bpy.data.lights.new("Softbox",'AREA')
    data.shape='RECTANGLE'
    data.size=w*S
    data.size_y=h*S
    data.energy=watts
    data.color=color
    o=node("Softbox",p,data=data)
    o.rotation_euler=(xyz(target)-o.location).to_track_quat('-Z','Y').to_euler()

def smooth(t,a,b):
    f=max(0,min(1,(t-a)/(b-a)))
    return f*f*(3-2*f)

def view(look,az,el,span,fstop=6.3):
    direction=Vector((sin(az)*cos(el),-cos(az)*cos(el),sin(el)))
    length=span*cam.data.lens/36.
    cam.location=xyz(look)+direction*length*S
    cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
    cam.data.dof.focus_distance=length*S
    cam.data.dof.aperture_fstop=fstop

def silicone(parent,p,R,H,m,rot=(0,0,0),bellows=False):
    # Section from the inner cavity around the contact land to the boss.
    section=[(.32,.75),(.46,.44),(.73,.18),(.925,.052),(.966,.014),(.985,0),
             (1,0),(1.009,.026),(1.002,.06),(.98,.073),(.928,.096),(.77,.233)]
    if bellows:
        section += [(.59,.374),(.59,.411),(.64,.439),(.83,.499),(.85,.54),(.83,.57),
                    (.58,.65),(.55,.684),(.56,.707),(.71,.743),(.72,.79),(.69,.814)]
    else:
        section += [(.65,.38),(.56,.58),(.545,.65),(.57,.68),(.57,.72),(.54,.746),(.5,.76)]
    section += [(.435,.88),(.43,1.),(.38,1.01),(.32,1.),(.32,.75)]
    n=128
    o=spun('Silicone skirt',p,[(r*R,z*H) for r,z in section],m,parent,rot,n)
    base=np.array([v.co[:] for v in o.data.vertices],float).reshape(-1,n,3)
    coord=np.arange(n)*32/n
    # Axial strain falls off to zero at the rigid ferrule.
    blend=np.clip(1-base[:,:,2]/(S*H),0,1)
    def update(row,relative=0.):
        v=base.copy()
        compression=np.interp(coord,np.arange(32),row[20:]*1000,period=32)
        v[:,:,2]+=S*compression*blend/max(.8,cos(relative))
        v[:,:,:2]*=(1+.23*np.sin(pi*blend)*compression/H)[:,:,None]
        o.data.vertices.foreach_set('co',v.astype(np.float32).reshape(-1))
        o.data.update()
    return update

def fastener(p,r,parent=None,rot=(0,0,0)):
    mount=node('Socket screw',p,parent,rot)
    cyl((0,0,0),r,r*.62,steel,mount,b=r*.12,n=24)
    cyl((0,0,r*.31),.47*r,.04*r,black,mount,n=6)

def glass():
    glass_mat=mat("Low iron float",(.76,.97,.94),.023,trans=1.)
    edge=mat("Polished green cut",(.055,.42,.32),.123,trans=.83)
    pane=box((0,0,-3.5),(460,300,7),glass_mat,.82,radius=7)
    pane.data.materials.append(edge)
    for face in list(pane.data.polygons)[2:]:
        face.material_index=1
    # Parallel roller beds, disconnected at the transfer gap.
    rubber=mat('Nitrile',(.018,.028,.034),.42,grain=(1.4,.19,.023))
    satin=mat('Satin steel',(.275,.345,.403),.355,.78)
    for base in (0,510):
        for i in range(-4,5):
            x=base+i*48
            cyl((x,0,-27),19.95,362,satin,rot=Y,b=1.4)
            for s in (-1,1):
                cyl((x,s*123,-27),20,28,rubber,rot=Y,b=.5)
                cyl((x,s*186,-27),7,15,dark,rot=Y,b=.5)
                fastener((x,s*204,-27),5,None,(s*-pi/2,0,0))
        for s in (-1,1):
            box((base,s*197,-38),(442,13,53),navy,3)
            box((base,s*204,-54),(426,1,3),orange,.35)
            for i in (-1,1):
                box((base+i*169,s*191,-170),(43,31,218),dark,3)
        box((base,0,-87),(428,382,22),navy,4)
    box((250,0,-297),(5500,5500,36),mat('Epoxy',(.073,.106,.149),.36,grain=(6,.22,.14)))
    for x in range(-1400,2000,220):
        box((x,800,270),(217,30,1250),navy,5)
        box((x,768,40),(11,43,830),dark,2)
    # Servo gantry extending out of the picture.
    head=node('Vacuum carriage')
    box((0,0,97),(318,55,34),orange,6,head)
    for s in (-1,1):
        box((0,s*27.5,97),(278,1,9),dark,.5,head)
        for x in (-121,-75,75,121):
            fastener((x,s*29,97),4,head,(-s*pi/2,0,0))
    for r,z,h,m in [(56,119,10,dark),(48,128,8,steel),(46,142,23,orange),(34,240,180,steel),
                    (36,168,7,dark),(37,178,4,orange),(48,345,165,navy)]:
        cyl((0,0,z),r,h,m,head,b=1.3)
    for phi in np.arange(8)*pi/4:
        fastener((51*cos(phi),51*sin(phi),125),3,head)
    lips=[]
    for x in (-127,127):
        box((x,0,69),(43,226,23),dark,3,head)
        box((x,0,82),(23,222,3),steel,1,head)
        for y in (-88,88):
            lips.append(silicone(head,(x,y,0),38,39,verm, bellows=True))
            for rr,z,h,m in [(17,40,6,black),(14,47,8,steel),(10,55,12,brass),
                             (15,86,5,steel),(11,92,8,brass),(7,98,6,black),(8,101,3,blue)]:
                cyl((x,y,z),rr,h,m,head,b=.7,n=6 if m==brass else 48)
            line([(x,y,101),(x,y,120),(.82*x,.92*y,144),(.43*x,.65*y,146),(.24*x,.28*y,139)],3.75,blue,head,True)
            for s in (-1,1):
                fastener((x+s*16,y*.68,84),3.45,head)
    lamp((-290,-340,730),(110,0,50),950,610,340,(1,.87,.74))
    lamp((450,440,512),(300,0,75),1020,940,116,(.75,.89,1))
    lamp((1010,-50,290),(420,0,103),515,175,655,(.73,.88,1))
    lamp((-420,250,182),(160,0,70),340,114,645,(.89,.97,1))
    def update(row,t):
        pane.location=xyz((row[0]*1000,0,row[1]*1000-3.5))
        head.location=xyz((row[16]*1000,0,row[17]*1000-39))
        for lip in lips:
            lip(row)
        lift=smooth(t,1.2,2.5)-smooth(t,3.5,4.78)
        view((row[16]*1000,-6,78+113*lift),.48-.86*smooth(t,0,6),.45+.17*cos(t*1.02),676-69*lift,5.2)
    return update

def repair():
    # Black ceramic glass, PVD perimeter rail and exposed bonded stack.
    screen=mat("OLED",(.004,.009,.016),.087,.19,.5)
    titanium=mat("Satin titanium",(.47,.38,.29),.26,.85,grain=(.3,.09,.003))
    gasket=mat("Adhesive",(.043,.049,.054),.5)
    board=mat("Solder mask",(.016,.075,.061),.34,.22)
    matting=mat("ESD mat",(.023,.083,.129),.47,grain=(.55,.31,.025))
    bench=mat('Bench',(.051,.065,.087),.44,grain=(2,.10,.022))
    box((80,0,-47),(12000,12000,44.8),bench,3)
    box((6,195,2),(340,77,25.2),navy,4,radius=10)
    for k in range(13):
        box((-148+23*k,175,15),(17,30,3.7),dark,1,radius=4)
        cyl((-148+23*k,175,21),4,9,steel,n=6,b=.4)
    box((67,0,-17.6),(570,406,14),matting,3,radius=18)
    for i in range(15):
        box((82,65+i*4,-10.19),(330,1.7,1),matting,.3)
    for i in range(7):
        box((-46+15*i,-95,-10.1),(1.2,55,1),matting,.28)
    # Loose socket drivers and tool tray behind the repair.
    for i in range(3):
        o=node('Driver',(-20+i*41,96+i*9,-6),rot=(0,0,-.27))
        for x,r,h,m in [(0,3.5,21,steel),(11,2.3,4,black),(17,1.7,9,steel),(23,1.05,5,steel)]:
            cyl((x,0,0),r,h,m,o,X,.22,6 if x==0 or x==23 else 40)
    o=node('Spudger',(204,83,-7.4),rot=(0,0,.85))
    cyl((0,0,0),3.2,86,dark,o,X,.75)
    for x in range(-28,-6,2):
        cyl((x,0,0),3.26,1,black,o,X,.15)
    box((-52,0,0),(24,5,1.1),steel,.47,o,radius=2)
    box((78,0,-6.5),(157,76,8.2),titanium,1.6,radius=12)
    box((78,0,-2.55),(154.9,73.9,.9),black,.2,radius=11.1)
    box((78,0,-2.12),(153.8,73,.40),gasket,.13,radius=10.8)
    box((78,0,-2.05),(147,67,.48),dark,.18,radius=8.9)
    box((62,0,-1.94),(89,61,.42),black,.12,radius=4)
    box((129,0,-2),(36,59,.58),board,.14,radius=5)
    # Flex connector, packaged ICs and exposed pads on the daughterboard.
    for y in (-13,1,15):
        box((123,y,-1.66),(9,10,.22),black,.07,radius=1)
        for j in range(8):
            for side in (-1,1):
                box((123+side*4.91,y-3.5+j,-1.66),(.78,.46,.12),brass,.02)
    for i in range(4):
        box((135+i*1.4,1,-1.66),(.81,15,.125),brass,.042)
    for j in range(7):
        box((142,-13+j*4,-1.66),(2.3,1.37,.23),dark,.07)
    box((111,0,-1.66),(5.3,38,.22),titanium,.09,radius=1)
    for k in range(2):
        box((68,-10+20*k,-1.655),(80,3,.12),dark,.045)
    for y in (-26,-16,19):
        box((136,y,-1.68),(12,5,.25),steel,.08,radius=1)
    for y in (-30,30):
        for x in (18,107,139):
            fastener((x,y,-1.90),1.15)
    for x in (29,49,116,134):
        box((x,-38,-6.34),(1.1,.1,6),gasket,.04)
    for x in (43,61):
        box((x,-38.25,-6.2),(14,.95,2.6),titanium,.38)
    for side in (-1,1):
        for j in range(6):
            cyl((156.5,side*(10+j*2.55),-6.3),.8,.22,black,rot=X,b=.06,n=24)
    box((156.52,0,-6.3),(2.9,9.2,.15),black,.05,rot=X,radius=1.4)
    display=node("Hinged OLED")
    box((78,0,-1.13),(155.8,74.92,.8),black,.23,display,radius=11.62)
    box((78,0,-.4),(155.65,74.8,.8),screen,.31,display,radius=11.56)
    box((8,0,.019),(5.1,21.7,.04),black,.015,display,radius=2.5)
    cyl((8,-6,.05),1.7,.032,dark,display)
    cyl((8,-6,.07),1.12,.03,mat('Lens',(.024,.034,.101),.07,.58),display)
    box((2.55,0,.035),(.68,12,.075),dark,.025,display,radius=.3)
    # Cup on a pivoting vacuum tool, fine knurling and articulated shank.
    tool=node("Puller")
    lip=silicone(tool,(0,0,0),20,20,mat("Amber silicone",(.89,.188,.022),.29,coat=.12,trans=.095))
    for z,r,h,m in [(20.35,10,2.8,black),(22,9.1,1.6,steel),(24,7.1,3.1,brass),
                    (27,5.7,5,dark),(33.5,9.4,10,blue),(39,8.7,1,steel),
                    (43,6.4,8,navy),(47.2,6.8,1.7,blue),(54,4.4,14,steel),
                    (62,6.8,4,black),(76,10,26,dark),(91,9.3,6,blue)]:
        cyl((0,0,z),r,h,m,tool,b=.3)
    for i in range(60):
        phi=2*pi*i/60
        cyl((9.32*cos(phi),9.32*sin(phi),33.5),.27,8.65,blue,tool,n=8)
    for z in range(66,89,2):
        cyl((0,0,z),10.15,.87,black,tool,b=.18)
    cyl((0,6,43),3.2,9,brass,tool,Y,.2)
    cyl((0,11,43),3.4,3,blue,tool,Y,.3)
    line([(0,11,43),(0,22,43),(-5,32,50),(-26,38,96),(-47,59,178)],1.96,black,tool,True)
    line([(0,0,90),(0,0,200)],4.8,steel,tool)
    lamp((-35,-127,213),(80,0,10),63,206,91,(1,.83,.67))
    lamp((72,190,139),(80,0,20),58,205,23,(.75,.91,1))
    lamp((245,-30,90),(117,0,18),35,53,133,(.86,.93,1))
    lamp((-94,97,71),(75,0,13),23,20,141,(1,.9,.8))
    def update(row,t):
        display.rotation_euler.y=-row[2]
        tool.location=xyz((row[16]*1000,0,row[17]*1000-20))
        tool.rotation_euler.y=-row[18]
        lip(row,row[18]-row[2])
        peak=smooth(t,1.3,3.93)-smooth(t,4.38,5.98)
        view((81+17*peak,-2,16+12*peak),.39+.49*smooth(t,0,5.98),.595-.337*peak,
             206-39*peak,8.8)
    return update

def hook():
    # Tile face is Y=0, positive outward motion maps to negative world Y.
    glaze=[mat("Celadon",tuple(np.array((.22,.437,.405))*v),.233,.035,.26,grain=(12,.16,.17))
           for v in (.88,.95,1.,1.06,1.12)]
    grout=mat("Limestone",(.66,.65,.58),.65,grain=(1.4,.4,.08))
    box((0,19,-126),(1600,20,1800),grout)
    for j in range(-5,5):
        for i in range(-6,7):
            box((i*104,5,j*199+15),(101.7,10,196.7),glaze[rng.integers(5)],1.75)
    box((0,-165,-381),(1620,370,36),mat("Travertine",(.58,.515,.411),.34,grain=(3,.22,.06)),4)
    # Off-axis foreground slats, casting broad shadows across the installation.
    for i in range(6):
        box((-552,-165,78*i-116),(65,366,14),grout,3,rot=(0,.36,0))
    group=node("Loaded hook")
    milk=mat("Silicone",(.82,.757,.63),.39,trans=.076)
    enamel=mat("Warm enamel",(.82,.76,.619),.24,coat=.39)
    bronze=mat("Champagne",(.65,.391,.157),.255,.84,grain=(.56,.13,.007))
    bottle=mat("Amber resin",(.221,.042,.008),.215,.055,.47,trans=.055)
    # Local X of the suction skirt points up the wall, local Z out of it.
    axis=node('Seal axis',(0,59,113),group,Y)
    lip=silicone(axis,(0,0,0),38,24,milk,(0,0,pi/2))
    for r,z,h,m in [(20,22,5,bronze),(24,26,6,enamel),(22,29.5,2,bronze),
                    (20.6,31,2,enamel),(11,34,5,bronze),(8.8,37,6,bronze)]:
        cyl((0,0,z),r,h,m,axis,b=.8)
    # Rounded open J section, captive load bail, and clamped neck.
    line([(0,23,113),(0,13,113),(0,9,104),(0,7,93),(0,-1,89),
          (0,-9,94),(0,-10,102)],4.35,bronze,group,True)
    cyl((0,-10,102),4.5,4.8,bronze,group,b=1.8)
    line([(-16,0,43),(-18,0,63),(-15,0,83),(-8,0,94),(0,0,95.6),
          (8,0,94),(15,0,83),(18,0,63),(16,0,43)],2.45,bronze,group,True)
    for sign in (-1,1):
        cyl((sign*16,0,44),4.8,7,bronze,group,X,.75)
        fastener((sign*19.5,0,44),2.8,group,(0,sign*pi/2,0))
    spun('Dispenser',(0,0,0),[(0,-96),(27,-96),(30,-95.7),(31.7,-94),(32,-90),
          (32,23),(31.7,27),(30,30),(28,32.4),(23,34),(17,35),(14,37),
          (14,43),(0,43)],bottle,group)
    for z,r,h,m in [(-92,32.2,2.4,bottle),(-84,32.1,1.4,bronze),(20,32.1,1.4,bronze),
                    (41,16,7,bronze),(49,14.6,10,black),(53.4,15,2,bronze),
                    (60,6.65,14,bronze),(66,11.3,8,enamel)]:
        cyl((0,0,z),r,h,m,group,b=.6)
    # Shallow vertical molded flutes read through highlight motion.
    for i in range(64):
        phi=2*pi*i/64
        cyl((31.26*cos(phi),31.26*sin(phi),-32),1.25,99,bottle,group,b=.62,n=14)
    box((0,-14,68),(17,47,6),enamel,1.35,group,radius=7)
    cyl((0,-32,64),4,5,bronze,group,b=.68)
    cyl((0,-32,61.5),2.3,.45,black,group)
    jack=node("Retracting support")
    box((95,-61,-10.4),(312,119,15.2),navy,4,jack,radius=12)
    box((95,-61,-1.5),(311,118,3),steel,1,jack,radius=11)
    box((99,-120,-8),(306,2,2),brass,.6,jack)
    # Support extends to an out-of-frame linear slide.
    box((394,-61,-10),(313,74,15),dark,2,jack)
    box((392,-61,-2),(312,62,3),steel,1,jack)
    for x in (-48,48):
        for y in (-13,-109):
            fastener((x,y,0),3.3,jack)
    lamp((-623,-336,477),(0,0,-102),820,343,317,(1,.804,.626))
    lamp((263,-336,137),(0,-45,-128),165,101,440,(.75,.894,1))
    lamp((-94,-329,-44),(0,-30,-115),39,36,286,(1,.90,.79))
    lamp((-38,-52,450),(0,-30,-84),186,190,91,(1,.952,.86))
    def update(row,t):
        group.location=xyz((0,-row[0]*1000,row[1]*1000))
        group.rotation_euler.x=row[2]
        jack.location=xyz((row[16]*1000,0,row[17]*1000))
        lip(row,row[2])
        focus=smooth(t,.53,2.46)-smooth(t,3.18,4.36)
        down=smooth(t,3.48,4.57)
        close=smooth(t,4.64,6.)
        view((0,-46,-89+53*focus-73*down-98*close),
             -.52-.45*smooth(t,.26,4.32)+.24*close,.128+.108*cos(t*.85),
             342-121*focus+113*down-137*close,6.7)
    return update

def setup(width,samples):
    global cam,steel,dark,black,navy,brass,orange,blue,verm
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine='CYCLES'
    pref=bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type='OPTIX'
    pref.get_devices()
    for d in pref.devices:
        d.use=(d.type=='OPTIX')
    devices=[d.name for d in pref.devices if d.use and d.type=='OPTIX']
    if not devices:
        raise RuntimeError("An OptiX GPU is required.")
    c=scene.cycles
    c.device='GPU'
    c.samples=samples
    c.seed=SEED
    c.use_denoising=True
    c.denoiser='OPTIX'
    c.max_bounces=8
    c.diffuse_bounces=2
    c.glossy_bounces=4
    c.transmission_bounces=6
    c.caustics_reflective=False
    c.caustics_refractive=False
    c.sample_clamp_indirect=5
    c.adaptive_threshold=.03
    scene.render.use_persistent_data=True
    scene.render.resolution_x=scene.render.resolution_y=width
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.compression=18
    scene.render.fps=24
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    scene.view_settings.exposure=.22
    scene.world=bpy.data.worlds.new("Studio")
    scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value=(.41,.51,.63,1.)
    bg.inputs['Strength'].default_value=.46
    cam=node('Camera',data=bpy.data.cameras.new("Close focus"))
    scene.camera=cam
    cam.data.lens=59
    cam.data.sensor_width=36
    cam.data.dof.use_dof=True
    steel=mat('Polished alloy',(.5,.57,.64),.265,.89,grain=(.68,.04,.002))
    dark=mat('Graphite',(.052,.067,.091),.26,.76)
    black=mat('Black elastomer',(.011,.014,.019),.38)
    navy=mat('Powder coat',(.026,.056,.088),.3,.28,grain=(.96,.1,.032))
    brass=mat('Brass',(.59,.348,.105),.236,.84)
    orange=mat('Safety orange',(.955,.235,.018),.257,.24,.3)
    blue=mat('Cerulean',(.016,.241,.54),.247,.32,.12)
    verm=mat('Vermilion',(.771,.072,.012),.348,grain=(.57,.11,.006))
    return scene,devices

def main():
    name,output,start,end,width,samples=sys.argv[sys.argv.index('--')+1:]
    out=Path(output).resolve()
    frames=out/'frames'
    frames.mkdir(exist_ok=True)
    stills=os.environ.get("STILLS","").strip()
    indices=[int(i) for i in stills.split(',') if i.strip()] if stills else list(range(int(start),int(end)))
    assert indices and min(indices)>=0 and max(indices)<144
    with np.load(out/"states.npz",allow_pickle=False) as archive:
        assert archive["scene"].item()==name
        states=archive["states"]
    assert states.shape==(144,52) and np.isfinite(states).all()
    scene,devices=setup(int(width),int(samples))
    update={'glass':glass,'repair':repair,'hook':hook}[name]()
    settings=dict(scene=name,blender=bpy.app.version_string,engine="Cycles OptiX",devices=devices,
                  seed=SEED,width=int(width),samples=int(samples),indices=indices,
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/f"render_{indices[0]:04d}_{indices[-1]:04d}_{width}.json").write_text(json.dumps(settings,indent=2))
    for i in indices:
        update(states[i],i/24.)
        bpy.context.view_layer.update()
        scene.render.filepath=str(frames/f"{i:04d}.png")
        bpy.ops.render.render(write_still=True)

if __name__=='__main__':
    main()

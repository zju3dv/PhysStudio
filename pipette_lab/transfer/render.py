"""Blender 4.2+  |  blender -b -P render.py -- OUT START END SIZE SAMPLES"""
import math
import os
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import (AREA, BOTTOM, BULB_Z, BORE, TIP, CUP_X, N, R, DX,
                   TAPER, column, smooth, FPS)

PI = math.pi
SC = bpy.context.scene
M = {}
dynamic = []
moving = False


def material(name, rgb, rough=0.25, metal=0., transmit=0., ior=1.46, emission=0.):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    shader = nt.nodes.get('Principled BSDF')
    for key,val in [('Base Color',(*rgb,1)),('Roughness',rough),('Metallic',metal),
                    ('IOR',ior),('Transmission Weight',transmit),
                    ('Emission Color',(*rgb,1)), ('Emission Strength',emission)]:
        shader.inputs[key].default_value = val
    if transmit:
        shadow = nt.nodes.new('ShaderNodeLightPath')
        clear = nt.nodes.new('ShaderNodeBsdfTransparent')
        mix = nt.nodes.new('ShaderNodeMixShader')
        clear.inputs[0].default_value = (*(np.array(rgb)*0.35+0.64),1.)
        nt.links.new(shadow.outputs['Is Shadow Ray'],mix.inputs[0])
        nt.links.new(shader.outputs[0],mix.inputs[1])
        nt.links.new(clear.outputs[0],mix.inputs[2])
        nt.links.new(mix.outputs[0],nt.nodes.get('Material Output').inputs['Surface'])
    M[name] = mat
    return shader


def palette():
    material('glass',(0.992,0.998,0.997),0.023,transmit=1.,ior=1.47)
    material('dye',(0.063,0.52,0.785),0.014,transmit=0.992,ior=1.335)
    material('bath',(0.943,0.978,0.985),0.012,transmit=1.,ior=1.333)
    material('sample',(0.175,0.65,0.84),0.012,transmit=1.,ior=1.335)
    for name, density in [('sample',0.055),('bath',0.005),('dye',0.115)]:
        nt = M[name].node_tree
        absorb = nt.nodes.new('ShaderNodeVolumeAbsorption')
        absorb.inputs['Color'].default_value=(0.025,0.69,0.96,1.)
        absorb.inputs['Density'].default_value=density
        nt.links.new(absorb.outputs[0],nt.nodes.get('Material Output').inputs['Volume'])

    material('body',(.92,.964,.986),.147,transmit=.946,ior=1.485)
    material('stem',(.929,.96,.981),.102,transmit=.97,ior=1.485)
    material('relief',(.89,.93,.95),.285,transmit=.62,ior=1.475)
    material('cyan',(.032,.086,.112),.52)
    material('blue',(.025,.113,.285),.328)
    material('dark',(.019,.023,.026),.46)
    material('white',(.69,.72,.701),.4)
    material('wax',(.76,.756,.667),.6)
    material('tape',(.64,.71,.688),.48)
    material('resin',(.061,.079,.089),.282,.05)
    material('joint',(.246,.262,.265),.42,.82)
    material('foam',(.065,.078,.085),.572)
    material('alu',(.55,.57,.59),.26,.83)
    material('paper',(.84,.82,.75),.67)
    material('slate',(0.088,0.123,0.131),0.4,0.10)
    material('steel',(0.5,0.51,0.52),0.31,0.91)
    material('brass',(0.35,0.36,0.37),0.24,0.91)
    material('ceramic',(0.53,0.52,0.50),0.34,0.66)
    material('gasket',(0.014,0.025,0.033),0.36)
    material('etch',(0.85,0.97,1.),0.26,emission=0.12)
    material('ink',(0.02,0.14,0.23),0.33)
    material('amber',(0.40,0.106,0.017),0.14,transmit=0.5)
    material('wall',(0.08,0.108,0.112),0.76)
    material('strip',(0.62,0.88,1.),emission=1.35)
    material('warm',(1.0,0.59,0.26),emission=3.0)


def mesh(name,verts,faces,mat,loc=(0,0,0),smooth_shade=True,sub=0):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts,[],faces)
    data.update()
    obj = bpy.data.objects.new(name,data)
    SC.collection.objects.link(obj)
    obj.location = loc
    data.materials.append(M[mat])
    if smooth_shade:
        data.polygons.foreach_set('use_smooth',np.ones(len(data.polygons),dtype=np.bool_))
    if sub:
        mod = obj.modifiers.new('Polish','SUBSURF')
        mod.render_levels = sub
    if moving:
        dynamic.append(obj)
    return obj


def box(name,pos,size,mat,bevel=0.):
    x,y,z = np.array(size)*0.5
    v = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
         (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    f = [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    obj = mesh(name,v,f,mat,pos,False)
    if bevel:
        mod = obj.modifiers.new('Edge radius','BEVEL')
        mod.width = bevel
        mod.segments = 5
        mod.harden_normals = True
        obj.modifiers.new('Normals','WEIGHTED_NORMAL')
    return obj


def revolve(name,pos,profile,mat,n=96,closed=False,spout=0):
    # Profile winds up along the outside and down along the bore.
    v,f = [],[]
    for r,z in profile:
        for i in range(n):
            a = 2*PI*i/n
            dr = 0.
            if spout:
                dr = 3.35*smooth(28.,34.,z)*math.exp(-((math.cos(a)-spout)**2+math.sin(a)**2)*20.)
            v.append(((r+dr)*math.cos(a),(r+dr)*math.sin(a),z+0.27*dr))
    for j in range(len(profile) if closed else len(profile)-1):
        b = ((j+1)%len(profile))*n
        for i in range(n):
            u = (i+1)%n
            f.append((j*n+i,j*n+u,b+u,b+i))
    if not closed:
        f.extend([tuple(reversed(range(n))),tuple(range(len(v)-n,len(v)))])
    return mesh(name,v,f,mat,pos)


def ring(pos,r,h,mat,width=0.08,n=72):
    b = min(width,h*0.24)
    return revolve(mat,pos,[(r-b,0),(r-b*0.25,b*0.25),(r,b),(r,h-b),
                    (r-b*0.25,h-b*0.25),(r-b,h),(r-2*b,h),(r-2*b,0)],mat,n,True)


def marks(x,y,z,r,a,step,count,length,mat,thickness):
    verts,faces = [],[]
    for j in range(count):
        span = length*(1.0 if j%5==0 else 0.52)/r
        for i in range(9):
            t = a+span*i/8.
            h = z+j*step
            k = len(verts)
            for off in [0.,thickness]:
                verts.append((x+r*math.cos(t),y+r*math.sin(t),h+off))
            if i:
                faces.append((k-2,k,k+1,k-1))
    mesh('Fired graduation',verts,faces,mat)


def glassware():
    for side in [-1,1]:
        x = side*CUP_X
        profile = [(0.2,0.45),(13,0.45),(14.7,0.20),(15.5,0.20),(16.38,0.43),
                   (16.97,0.93),(17.17,1.72),(17.2,3.0),(17.2,26),(17.2,28)]
        profile += [(17.2,z) for z in np.arange(28.5,33.1,0.5)]
        profile += [(17.33,33.42),(17.75,33.68),(17.92,34.01),(17.84,34.44),
                    (17.53,34.73),(17.13,34.78),(16.63,34.55),(16.3,34.19),(16.1,33.27)]
        profile += [(16.1,z) for z in np.arange(33.,27.9,-0.5)]
        profile += [(16.1,4),(15.97,3.28),(15.58,2.64),(14.86,2.25),(13.5,BOTTOM),(0.2,BOTTOM)]
        revolve('Borosilicate beaker',(x,0,0),profile,'glass',n=160,spout=side)
        graduations(x,side)
        # Close the small rounded foot against the counter.
        ring((x,0,0),15.04,0.211,'glass',.16)
    box('Optical bench',(0,0,-3.5),(660,640,7),'slate',1)
    backdrop()

def backdrop():

    # Frosted sash, charcoal alcove, instrument enclosure and soft reflected strips.
    box('Wall',(0,360,146),(1400,10,540),'wall')
    material('diffuser',(.75,.873,.935),.61,emission=1.22)
    box('Window',(-244,260,146),(302,6,386),'diffuser',1.)
    box('Edge',(-93,252,146),(7,9,366),'alu',1.)
    for i in range(9):
        box('Blind',(-248,247,35+i*24),(316,7,2.45),'white',.4)
    box('Door',(180,260,98),(238,27,256),'cyan',3.7)
    box('Inset',(167,245,118),(173,8,68),'dark',3.2)
    for y in (102,126,146):
        box('Env light',(115,239,y),(60,2,1.1),'diffuser',.16)
    box('Horizon',(-7,334,112),(108,11,254),'dark',2.)
    box('Rim',(-57,325,112),(4,16,254),'steel',1.)
    # Angled sample rack, borosilicate vials with polypropylene screw caps.
    box('Rack',(-74,56,9),(73,42,18),'white',2.1)
    box('Top lip',(-74,56,18.3),(72.9,41.7,1.6),'white',.65)
    for i in range(4):
        for j in range(2):
            x=-98+16*i
            y=47+18*j
            ring((x,y,19.),7.2,.42,'resin')
            if (i,j) in [(2,0),(3,1)]:continue
            h=42.+(i*3+j)%4
            revolve('Sample vial',(x,y,0),[(.1,18.9),(6.05,18.9),(6.08,h-5),(5.85,h-4),(4.95,h-3),(4.95,h),(4.45,h),(4.46,h-3),(5.55,h-5),(5.56,19.4),(.1,19.4)],'glass',52)
            revolve('Buffer',(x,y,0),[(.1,19.5),(5.52,19.5),(5.52,h-12),(5.14,h-12.3),(.1,h-12.35)],'sample' if (i+j)%3==1 else 'bath',40)
            ring((x,y,21),6.11,10,'paper')
            cap='blue' if (i+j)%3 else 'white'
            revolve('Closure',(x,y,h-2),[(.01,0),(6.53,0),(6.55,5.75),(6.,6.),(.01,6)],cap,56)
            for n in range(34):
                phi=2*PI*n/34.
                ob=box('Rib',(x+6.55*math.cos(phi),y+6.55*math.sin(phi),h+.92),(.21,.46,4.86),cap)
                ob.rotation_euler[2]=phi
            lettering('S - 0'+str(2*i+j+1),(x,y-6.22,26.),0,1.9,'ink')
    # One labelled amber stock bottle, outside the pipette travel envelope.
    x,y=95,93
    revolve('Bottle',(x,y,0),[(0.1,0),(22,0),(24,.7),(25,2.2),(25,56),(24,59),(21,62),(12,66),(11,69),(11,74),(.1,74)],'amber',108)
    ring((x,y,13.),25.2,34,'wax')
    ring((x,y,42.),25.27,1.66,'cyan')
    revolve('Safety closure',(x,y,70),[(.1,0),(13.6,0),(13.9,.4),(13.85,14),(13,15),(.1,15)],'dark',72)
    for i in range(52):
        theta=i*2*PI/52.
        box('Knurl',(x+13.85*math.sin(theta),y+13.85*math.cos(theta),78.4),(.49,.49,11.9),'resin')
    lettering('BUFFER',(x-4,y-25.67,36.),-.16,3.35,'ink')
    for i,w in enumerate([13.,11.,8.,15.,10.]):
        box('Lot print',(x-4,y-25.4,32-i*1.7),(w,.08,.43),'ink')
    box('Back edge',(2,240,4),(530,8,7),'joint',.86)
    # The blue silicone work mat grounds the beakers.
    box('Counter',(0,0,-11.5),(920,740,10),'slate',3)
    for key in ['stem','body','foam','joint','slate','ceramic','steel','gasket']:
        tree=M[key].node_tree
        nodes=tree.nodes
        pos=nodes.new('ShaderNodeTexCoord')
        grain=nodes.new('ShaderNodeTexNoise')
        grain.inputs['Scale'].default_value=8. if key!='slate' else 2.1
        grain.inputs['Detail'].default_value=3.
        rough=nodes.new('ShaderNodeBump')
        rough.inputs['Strength'].default_value=.105 if key in ('stem','body') else .21
        rough.inputs['Distance'].default_value=.007 if key in ('stem','body') else .022
        tree.links.new(pos.outputs['Object'],grain.inputs['Vector'])
        tree.links.new(grain.outputs['Fac'],rough.inputs['Height'])
        tree.links.new(rough.outputs[0],nodes.get('Principled BSDF').inputs['Normal'])

def lettering(txt,pos,angle,size,mat):
    curve=bpy.data.curves.new('Screen print','FONT')
    curve.body=txt
    curve.align_x='CENTER'
    curve.align_y='CENTER'
    curve.size=size
    curve.resolution_u=4
    obj=bpy.data.objects.new('Print',curve)
    SC.collection.objects.link(obj)
    obj.location=pos
    obj.rotation_euler=(PI/2.,0,angle)
    curve.materials.append(M[mat])
    if moving: dynamic.append(obj)

def graduations(x,sign):
    for value in [5,10,15,20]:
        h=BOTTOM+1000*value/AREA
        phi=.51 if sign>0 else -.49
        marks(x,0,h,17.24,phi-PI/2-.125,1,1,4.3,'etch',.155)
        for j in range(1,5):
            if value<20:
                marks(x,0,h+1000*j/AREA,17.24,phi-PI/2-.067,1,1,2.3,'etch',.105)
        a=phi-.255
        lettering(str(value),(x+17.32*math.sin(a),-17.32*math.cos(a),h),a,1.96,'etch')
    lettering('mL',(x+17.32*math.sin(a),-17.32*math.cos(a),h+2.9),a,1.89,'etch')
    a=phi-.855
    lettering('25 mL',(x+17.46*math.sin(a),-17.46*math.cos(a),23.1),a,1.99,'etch')
    lettering('± 5 %',(x+17.46*math.sin(a),-17.46*math.cos(a),21.13),a,1.32,'etch')
def surface(c,x,level,field):
    n = 144
    angle = np.arange(n)*(2*PI/n)
    radii = np.linspace(16.055,0.015,67)[:,None]
    u = radii*np.cos(angle)
    v = radii*np.sin(angle)
    # Bilinear reconstruction with a no-flux extension at the wall.
    a = u/DX+N//2
    b = v/DX+N//2
    i,j = a.astype(int),b.astype(int)
    a,b = a-i,b-j
    z = ((1-a)*((1-b)*field[i,j]+b*field[i,j+1])+
         a*((1-b)*field[i+1,j]+b*field[i+1,j+1]))
    z += level+0.58*np.exp((radii-16.055)/0.44)-0.031
    h = [(0.1,2.14),(13.5,2.14),(14.79,2.3),(15.49,2.7),(15.91,3.35),(16.055,4.)]
    verts = [(r*math.cos(t),r*math.sin(t),l) for r,l in h for t in angle]
    verts.extend(np.stack([u,v,z],axis=-1).reshape(-1,3).tolist())
    rings = len(verts)//n
    faces = [(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
             for j in range(rings-1) for i in range(n)]
    faces += [tuple(reversed(range(n))),tuple(range(len(verts)-n,len(verts)))]
    mesh('Free surface',verts,faces,'bath' if c else 'sample',(x,0,0),sub=0)


def instrument(cache,tri):
    x,z,gap = map(float,cache['pose'])
    b = z+BULB_Z

    # Remove the fictitious integration disk at the pneumatic port before
    # solidifying the actual thin polymer wall. Keep the neck linked optically.
    bulb=mesh('Flexible reservoir',cache['x'][:-1].tolist(),tri[:-32],'body',(x,0,b),sub=2)
    wall=bulb.modifiers.new('Blow moulded wall','SOLIDIFY')
    wall.thickness=.315
    wall.offset=0.
    revolve('Transfer pipette',(x,0,z),[(1.23,0),(1.267,.012),(1.28,.043),(1.292,.28),
        (2.935,38.72),(2.95,39.4),(2.95,83.1),(2.968,84.03),(2.626,84.03),(2.58,83.16),(2.58,39.0),
        (TIP,.14),(TIP+.015,.03),(1.062,0)],'stem',n=112,closed=True)
    # Material marks are placed from the bore's true volume integral.
    for q in range(2,14):
        a=column(100*q)
        r=1.28+(2.95-1.28)*min(a/TAPER,1.)
        marks(x,0,z+a,r+.023,-1.95,1.,1,3.68 if q%5==0 else 1.92,'relief',.176)
        if q in (5,10):
            lettering(str(q/10.),(x-.36,-r-.06,z+a+1.49),-.13,1.55,'relief')
    for sign in (-1.,1.):
        def at(offset,depth=0.,height=18.5):
            return (x+sign*(gap+offset),depth,b+height)
        box('Compliance pad',at(.92),(1.6,10.7,17.2),'foam',.75)
        for j in range(13):
            box('Grip ribs',at(.172,0,11.4+1.18*j),(.243,9.03,.44),'gasket',.11)
        box('Shoe',at(2.7),(2.12,11.,18.25),'joint',.64)
        box('Arm',at(2.8,11.4),(3.,17.8,12.55),'resin',.66)
        for h in [13.05,23.95]:
            for rad,depth,ht,mat,n in [(.79,-5.46,.14,'dark',48),(.665,-5.55,.19,'steel',48),(.378,-5.72,.03,'dark',6)]:
                socket=revolve('Fastener',at(2.69,depth,h),[(.01,0),(rad,0),(rad,ht*.7),(rad-.021,ht),(.01,ht)],mat,n)
                socket.rotation_euler=(PI/2.,0.,0.)
        box('Slide',at(3.,20.2),(6.22,4.2,14.5),'joint',.8)
    box('Linear stage',(x,24.,b+18.5),(37,5.,8.),'resin',.65)
    box('Beam',(x,48.,b+18.5),(8,48,8),'joint',1)
    box('Support',(x,72.,b+64),(10.56,10.,102),'resin',1.)
    vol = cache['s'][2]
    if vol>0.04:
        h = column(float(vol))
        r = TIP+(BORE-TIP)*min(h/TAPER,1.)-0.025
        profile = [(0.04,0.07),(TIP-0.025,0.07)]
        if h>TAPER:
            profile += [(BORE-0.025,TAPER)]
        profile += [(r,h),(0.94*r,h+0.13),(0.87*r,h+0.04),(0.7*r,h-0.02),(0.08,h-0.11)]
        revolve('Liquid column',(x,0,z),profile,'dye')
    pendant,neck = cache['s'][5:7]
    if pendant>0.2:
        pendant_mesh(x,z,float(pendant),float(neck))
    for volume,px,pz,vz,t0,t1 in cache['drops']:
        if volume>0 and t1<0:
            radius = (0.75*float(volume)/PI)**(1./3.)
            age = float(cache['t'])-t0
            stretch = 1.0+0.18*math.cos(190*age)*math.exp(-30*age)
            profile = [(radius*math.cos(t)/math.sqrt(stretch),radius*math.sin(t)*stretch)
                       for t in np.linspace(-PI/2+0.001,PI/2-0.001,48)]
            revolve('Free drop',(px,0,pz),profile,'dye')


def pendant_mesh(x,z,vol,neck):
    r = (0.75*vol/PI)**(1./3.)
    lam = min(1.,vol/48.)**1.7
    # A pinned cap progressively joins a thinning ligament. Normalize the
    # axial scale by the frustum integral so reconstruction retains volume.
    base = min(1.097,r*1.65)
    profile = [(r*math.cos(t),r*(1+math.sin(t)))
               for t in np.linspace(-PI*0.499,0.46,25)]
    profile += [(r*0.74,r*1.62),(base*(1.0-0.74*neck),r*(1.75+0.39*lam+0.52*neck)),
                (base*0.97,r*(1.86+0.48*lam+0.67*neck)),(base,r*(1.91+0.48*lam+0.67*neck))]
    geom = sum(PI*(b-a)*(u*u+u*v+v*v)/3 for (u,a),(v,b) in zip(profile,profile[1:]))
    profile = [(rr,(zz-profile[-1][1])*vol/geom+0.09) for rr,zz in profile]
    revolve('Pendant',(x,0,z),profile,'dye')


def aim(obj,target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def studio():
    for name,loc,target,width,height,power,rgb in [

        ('Side window',(-81,-31,142),(0,0,66),23,173,139000,(.91,.96,1.)),
        ('Key',(-98,55,120),(0,0,48),44,188,179000,(1.,.986,.945)),
        ('Long strip',(62,-65,104),(0,0,76),11,174,85800,(.86,.925,1.)),
        ('Bath strip',(24,54,99),(21,1,17),77,5,37900,(.92,.965,1.)),
        ('Return',(83,66,133),(0,0,66),42,118,98600,(1.,.935,.83))]:
        l = bpy.data.lights.new(name,'AREA')
        l.shape = 'RECTANGLE'
        l.size,l.size_y,l.energy,l.color = width,height,power,rgb
        obj = bpy.data.objects.new(name,l)
        SC.collection.objects.link(obj)
        obj.location = loc
        aim(obj,target)
    data = bpy.data.cameras.new('Macro')
    obj = bpy.data.objects.new('Macro',data)
    SC.collection.objects.link(obj)
    SC.camera = obj
    data.lens = 91
    data.clip_end = 1500
    data.dof.use_dof = True
    data.dof.aperture_blades = 9


def camera(frame,pose):
    x,z,_ = pose
    # Deliberate cuts between the actuator, transfer and impact scales.

    if frame<26:
        u=smooth(0,27,frame)
        focus=(x,0,z+BULB_Z+14.+u*3.)
        width,angle,az=61.-10.*u,.105,.35-.25*u
    elif frame<75:
        u=smooth(42,73,frame)
        focus=(x,0,30.+u*18.)
        width,angle,az=42.+u*31.,.141,.18-.12*u
    elif frame<140:
        u=smooth(75,135,frame)
        focus=(x*.42,0,77.+9.*smooth(75,97,frame))
        width,angle,az=184.+u*17.,.085,.21-u*.42
    elif frame<190:
        u=smooth(140,190,frame)
        focus=(x,0,31.+1.9*u)
        width,angle,az=45.-u*5,.28+.077*u,.19-u*.17
    else:
        u=smooth(190,239,frame)
        focus=(x,0,25.1-u*5)
        width,angle,az=41.-6*u,.85+u*.23,-.42+.39*u
    obj = SC.camera
    dist = width*obj.data.lens/36.
    obj.location = Vector(focus)+dist*Vector((math.sin(az)*math.cos(angle),
                                      -math.cos(az)*math.cos(angle),math.sin(angle)))
    aim(obj,focus)
    obj.data.dof.focus_distance = dist
    obj.data.dof.aperture_fstop = 0.058 if frame>=190 else (0.024 if frame<75 or frame>=140 else 0.0057)


def setup(size,samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global SC
    SC = bpy.context.scene
    SC.render.engine = 'CYCLES'
    SC.render.use_persistent_data = True
    SC.cycles.samples = samples
    SC.cycles.use_denoising = True
    if os.getenv('PIPETTE_DEVICE','OPTIX')=='OPTIX':
        SC.cycles.denoiser = 'OPTIX'
        if hasattr(SC.cycles,'denoising_use_gpu'):
            SC.cycles.denoising_use_gpu = True
    SC.render.image_settings.compression=8
    SC.cycles.max_bounces = 20
    SC.cycles.transmission_bounces = 18
    SC.cycles.glossy_bounces = 5
    SC.cycles.diffuse_bounces = 2
    SC.cycles.sample_clamp_indirect = 5.
    SC.cycles.use_adaptive_sampling = True
    SC.cycles.adaptive_threshold = 0.015
    SC.cycles.caustics_reflective = False
    SC.cycles.caustics_refractive = False
    backend = os.environ.get('PIPETTE_DEVICE','OPTIX').upper()
    if backend!='CPU':
        pref = bpy.context.preferences.addons['cycles'].preferences
        pref.compute_device_type = backend
        pref.get_devices()
        for d in pref.devices:
            d.use = d.type==backend
        if not any(d.use for d in pref.devices):
            raise RuntimeError('No '+backend+' device. Set PIPETTE_DEVICE=CPU for CPU tests.')
        SC.cycles.device = 'GPU'
        print('Cycles devices:',[d.name for d in pref.devices if d.use],flush=True)
    SC.render.resolution_x = SC.render.resolution_y = size
    SC.render.resolution_percentage = 100
    SC.render.image_settings.file_format = 'PNG'
    SC.render.image_settings.color_mode = 'RGB'
    SC.render.image_settings.color_depth = '8'
    SC.render.fps = FPS
    SC.world = bpy.data.worlds.new('Lab')
    SC.world.color = (0.115,0.13,0.132)
    SC.view_settings.view_transform = 'AgX'
    SC.view_settings.look = 'AgX - Medium High Contrast'
    palette()
    glassware()
    studio()


def main(args):
    global moving
    if args[0]=='transfer':args=args[1:]
    path = Path(args[0]).resolve()
    start,end,size,samples = map(int,args[1:])
    (path/'frames').mkdir(parents=True,exist_ok=True)
    tri = np.load(path/'mesh.npz')['tri'].tolist()
    setup(size,samples)
    moving = True
    for frame in (map(int,os.getenv('STILLS').split(',')) if os.getenv('STILLS') else range(start,end)):
        while dynamic:
            obj = dynamic.pop()
            data = obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            (bpy.data.meshes if isinstance(data,bpy.types.Mesh) else bpy.data.curves).remove(data)
        SC.frame_set(frame)
        with np.load(path/'states'/('%04d.npz'%frame)) as cache:
            for c,x in enumerate([-CUP_X,CUP_X]):
                surface(c,x,BOTTOM+cache['s'][7+c]/AREA,cache['h'][c])
            instrument(cache,tri)
            camera(frame,cache['pose'])
        SC.render.filepath = str(path/'frames'/('%04d.png'%frame))
        print('Rendering',SC.render.filepath,flush=True)
        bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    main(sys.argv[sys.argv.index('--')+1:])

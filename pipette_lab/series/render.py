"""Blender 4.2+  |  blender -b -P render.py -- CASE OUT START END SIZE SAMPLES"""
import math
import os
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from series import *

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


def revolve(name,pos,profile,mat,n=96,closed=False):
    # Profile winds up along the outside and down along the bore.
    v,f = [],[]
    for r,z in profile:
        for i in range(n):
            a = 2*PI*i/n
            v.append((r*math.cos(a),r*math.sin(a),z))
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


def aim(obj,target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def studio():
    for name,loc,target,width,height,power,rgb in [
        ('Kicker',(8,37,27),(0,0,0),31,1.68,6900,(.85,.94,1.)),
        ('Water strip',(33,64,105),(20,0,17),63,3.6,25500,(0.80,0.95,1.)),
        ('Window',(-86,51,129),(0,0,38),122,157,237000,(.938,.96,1.)),
        ('Reflection',(-41,-57,81),(0,0,50),5,104,14500,(1.,1.,1.)),
        ('Fill',(42,-86,113),(0,0,43),105,139,88100,(1.,.965,.92)),
        ('Return',(93,61,78),(0,0,60),19,160,72300,(1.,.99,.972))]:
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


def setup(size,samples,case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global SC
    SC = bpy.context.scene
    SC.render.engine = 'CYCLES'
    SC.render.use_persistent_data = True
    SC.cycles.samples = samples
    SC.cycles.use_denoising = True
    if os.getenv('PIPETTE_DEVICE','OPTIX').upper()=='OPTIX':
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
    SC.cycles.adaptive_threshold = 0.023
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
    SC.world.color = (0.19,0.23,0.29)
    SC.view_settings.view_transform = 'AgX'
    SC.view_settings.look = 'AgX - Medium High Contrast'
    palette()
    bench(case)
    studio()
    SC.camera.data.clip_start=.02
    SC.camera.data.lens=105.


def palette():
    material('glass',(.977,.996,.994),.026,transmit=1.,ior=1.49)
    material('quartz',(.98,.997,1.),.035,transmit=.99,ior=1.46)
    material('poly',(.956,.977,.994),.088,transmit=.981,ior=1.46)
    for name,color,density in [
        ('gold',(.995,.43,.064),.96), ('0',(.033,.696,.88),.225),
        ('1',(.996,.405,.044),.22), ('2',(.976,.052,.255),.205),('3',(.28,.14,.84),.188)]:
        tint = .18+.816*np.array(color)
        material(name,tint,.025,transmit=.972,ior=1.36)
        nt = M[name].node_tree
        absorb = nt.nodes.new('ShaderNodeVolumeAbsorption')
        absorb.inputs['Color'].default_value = (*color,1.)
        absorb.inputs['Density'].default_value = density
        nt.links.new(absorb.outputs[0],nt.nodes.get('Material Output').inputs['Volume'])
    material('buffer',(.977,.995,1.),.02,transmit=1.,ior=1.333)
    material('steel',(.41,.46,.51),.225,.93)
    material('edge',(.12,.15,.185),.31,.78)
    material('graphite',(.018,.034,.045),.32,.45)
    material('blue',(.025,.193,.237),.29,.24)
    material('ivory',(.72,.731,.717),.25)
    material('alumina',(.53,.598,.65),.28,.25)
    material('mark',(.047,.085,.115),.33)
    material('bench',(.416,.482,.535),.29,.24)
    material('black',(.004,.008,.011),.5)
    material('frost',(.51,.63,.73),.37,.09,emission=.35)
    material('light',(.85,.94,1.),.36,emission=2.)
    material('warm',(1.,.61,.32),.32,emission=1.2)
    for name,scale,height in [('bench',3,.025),('edge',12,.01),('graphite',18,.014),
                              ('alumina',9,.009),('steel',26,.006),('ivory',16,.008)]:
        nt = M[name].node_tree
        co = nt.nodes.new('ShaderNodeTexCoord')
        n = nt.nodes.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = 2.5
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = .28
        bump.inputs['Distance'].default_value = height
        nt.links.new(co.outputs['Object'],n.inputs['Vector'])
        nt.links.new(n.outputs['Fac'],bump.inputs['Height'])
        nt.links.new(bump.outputs[0],nt.nodes.get('Principled BSDF').inputs['Normal'])

def bench(case):
    # Negative fill and soft daylight banks reflected in the glass.
    box('Rear wall',(0,165,35),(600,6,200),'edge')
    for x in [-110,-32,56]:
        box('North window',(x,150,45),(71,2,126),'light')
    for sign in [-1,1]:
        box('Black flag',(sign*68,10,33),(2,70,76),'black')
    if case=='bridge':
        box('Stage',(0,0,-4.2),(95,76,5.4),'graphite',.65)
        box('Light table',(0,0,-1.31),(26,17,.62),'frost',.26)
        box('Slide',(0,7.5,-.5),(61,24,1),'glass',.105)
        for y in [-6.8,-5.3,11,14]:
            box('Carriage',(0,y,-1.03),(51,1.17,.88),'edge',.11)
            box('Lip',(0,y-.37,-.59),(51,.13,.075),'steel',.03)
        for x in [-16,16]:
            box('Clip',(x,-3.8,.09),(2.8,3,.18),'steel',.08)
        for i in range(-34,35):
            box('Scale',(i*.25,-3.92,-.022),(.022,.52 if i%4==0 else .22,.015),'mark',.004)
        for j in range(4):
            box('Microscopy glass',(4.*j,22.+j*.7,.52+j*1.03),(60,16,1),'glass',.12)
        box('Microscope base',(1,39,-.5),(53,14,6),'edge',1.)
        box('Substage',(0,26,7),(51,5,8),'graphite',.54)
        box('Rim',(0,23,3.5),(47,.43,.46),'steel',.15)
        box('Strip',(-14,21,8),(1.,1.,12),'warm')
    else:
        box('Surface',(0,0,-2.7),(490,478,5.4),'bench',1.)
        for x,y,h,r in [(-31,70,52,12),(17,84,44,13),(45,64,37,10)]:
            revolve('Reagent',(x,y,0),[(.1,.1),(r-.8,.1),(r,.8),(r,h-12),(r-.5,h-9),
                              (6.5,h-4),(6.5,h),(.1,h)],'glass',64)
            ring((x,y,5),r+.06,h*.43,'ivory',.035)
            revolve('Cap',(x,y,h),[(.1,0),(7.,0),(7.,6.8),(6.9,7.1),(.1,7.1)],'blue',48)
        plate()

def lens(f,pose,case):
    if case=='bridge':
        x,z,_ = pose
        a,b,c,d = smooth(0,35,f),smooth(55,94,f),smooth(117,140,f),smooth(143,191,f)
        width = 15.-9.65*a+3.52*b-.55*c-1.42*d
        angle = .31-.17*a+.125*b+.07*c+.43*d
        az = -.33+.38*a+.10*b-.24*c-.18*d
        focus = (x*(.5+.5*a-.74*b-.26*c),0,3.43-2.24*a+1.01*b-.96*smooth(93,117,f)-.68*c-.14*d)
        stop = .044+.052*a-.029*b+.057*d
    else:
        y,z = pose[:2]
        a,b,c,d = smooth(0,51,f),smooth(52,78,f),smooth(80,110,f),smooth(153,191,f)
        width = 46.-5.5*a+16*b-15.65*c+1.7*d
        angle = .35-.14*a+.50*b-.53*c+.84*d
        az = -.19+.11*a+.31*b-.30*c+.20*d
        focus = (0,y,13.6-3.5*a+2.1*b-1.85*c-4.26*d)
        stop = .024+.001*a+.008*b-.018*c+.02*d
    cam = SC.camera
    dist = width*cam.data.lens/36.
    cam.location = Vector(focus)+dist*Vector((math.sin(az)*math.cos(angle),
                                  -math.cos(az)*math.cos(angle),math.sin(angle)))
    aim(cam,focus)
    cam.data.dof.focus_distance = dist
    cam.data.dof.aperture_fstop = stop

def pendant(pos,v,a,mat):
    if v<1.e-5:
        return
    h = cap_height(v,a)
    R = (a*a+h*h)/(2*h)
    p = [(R*math.sin(t),R*(1-math.cos(t))-h)
         for t in np.linspace(.0003,math.acos(1-h/R),56)]
    revolve('Hanging meniscus',pos,p,mat,112)

def sessile(x,v,a):
    h = cap_height(v,a)
    R = (a*a+h*h)/(2*h)
    p = [(.01,0),(.92*a,0)]
    p += [(R*math.sin(t),h-R*(1-math.cos(t)))
          for t in np.linspace(math.acos(1-h/R),.0005,52)]
    revolve('Sessile drop',(x,0,.002),p,'gold',160)

def joined(h):
    # Clip the height grid at a subcell contact contour. Reuse shared
    # intersections so the refracting surface remains a closed manifold.
    h = (4*h+np.roll(h,1,0)+np.roll(h,-1,0)+np.roll(h,1,1)+np.roll(h,-1,1))/8
    level = .027
    x,y = np.where(h>level)
    ids = -np.ones(h.shape,int)
    ids[x,y] = np.arange(len(x))
    v = np.stack([(x-GRID//2)*DX,(y-GRID//2)*DX,h[x,y]],axis=-1).tolist()
    cells = np.stack([ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],axis=-1)
    full = np.min(cells,axis=-1)>=0
    faces = cells[full].tolist()
    cuts = {}
    rim = {}
    for i,j in np.argwhere((~full)&(np.max(cells,axis=-1)>=0)):
        corners = [(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
        face = []
        for a,b in zip(corners,corners[1:]+corners[:1]):
            if ids[a]>=0:
                face.append(ids[a])
            if (ids[a]>=0)!=(ids[b]>=0):
                key = tuple(sorted([a,b]))
                if key not in cuts:
                    t = (level-h[a])/(h[b]-h[a])
                    xy = (np.array(a)*(1-t)+np.array(b)*t-GRID//2)*DX
                    cuts[key] = len(v)
                    v.append([*xy,level])
                face.append(cuts[key])
                if ids[a]>=0:
                    first = face[-1]
                else:
                    last = face[-1]
        rim[first] = last
        faces.append(face)
    order = [next(iter(rim))]
    for _ in range(len(rim)-1):
        order.append(rim[order[-1]])
    assert rim[order[-1]]==order[0] and len(set(order))==len(order)
    v = np.array(v)
    contour = v[order]
    for _ in range(7):
        contour = (np.roll(contour,1,0)+np.roll(contour,-1,0)+contour*2)/4.
    direction = np.roll(contour,-1,0)-np.roll(contour,1,0)
    outward = np.stack((direction[:,1],-direction[:,0],np.zeros(len(order))),axis=-1)
    outward /= np.linalg.norm(outward,axis=1)[:,None]
    v[order] = contour
    foot = contour+.046*outward
    foot[:,2] = 0
    n = len(v)
    for k,i in enumerate(order):
        u = (k+1)%len(order)
        faces.append((order[u],i,n+k,n+u))
    faces.append(tuple(reversed(range(n,n+len(order)))))
    obj = mesh('Contact line',np.vstack([v,foot]).tolist(),faces,'gold',(0,0,.002))
    obj.data.polygons[-1].use_smooth = False

def bridge_frame(f,pose,s,cache):
    x,z,_ = pose
    pos = (x,0,z)
    revolve('Capillary',pos,[(.534,0),(.565,.009),(.59,.053),(.612,.28),(.95,5.2),
            (1.08,6.),(1.08,12.),(.864,12.),(.864,6.),(.476,.27),(.467,.05),(.475,0)],'quartz',144,True)
    revolve('Reagent',pos,[(.005,.005),(.458,.005),(.466,.27),(.852,6.),(.852,10.),(.01,10.)],'gold',112)
    ring((x,0,z+5.54),1.13,.19,'steel',.05)
    ring((x,0,z+6.02),1.34,1.6,'edge',.14)
    ring((x,0,z+6.12),1.36,.18,'steel',.04)
    ring((x,0,z+7.42),1.59,6.,'graphite',.15)
    for j in range(7):
        ring((x,0,z+7.65+.29*j),1.615,.12,'edge',.035)
    if s[1]:
        p = [(.01,0),(.94*cache['radii'][f,0],0)]
        p += [(r,t) for r,t in zip(cache['radii'][f],np.linspace(0,z,N))]
        revolve('Liquid bridge',(x,0,.002),p,'gold',160)
    else:
        pendant(pos,float(s[0]),LIP,'gold')
    if s[8]:
        joined(cache['surface'][f])
    else:
        for j in range(int(s[2])):
            sessile((j-.5)*SEP,s[4+j*2],s[5+j*2])

def deck(x,y,top,inner,outer,mat):
    # A solid sheet with an open cylindrical port and square outside.
    n = 80
    verts,faces = [],[]
    for r,h in [(inner,top-.58),(outer,top-.58),(outer,top),(inner,top)]:
        for t in np.arange(n)*2*PI/n:
            c,s = math.cos(t),math.sin(t)
            w = r/max(abs(c),abs(s)) if r==outer else r
            verts.append((w*c,w*s,h))
    for j in range(4):
        for i in range(n):
            a,b = j*n,((j+1)%4)*n
            k = (i+1)%n
            faces.append((a+i,a+k,b+k,b+i))
    mesh('Plate web',verts,faces,mat,(x,y,0),False)

def plate():
    for i in range(4):
        x = (i-1.5)*PITCH
        for j in range(4):
            donor = j==3
            y = SOURCE if donor else j*PITCH
            top = 11.45 if donor else 7.45
            r = DONOR_R if donor else WELL_R
            profile = [(.05,.14),(r-.15,.14),(r+.18,.2),(r+.35,.39),(r+.39,.63),
                       (r+.39,top-.2),(r+.42,top),(r+.45,top+.12),(r+.43,top+.23),
                       (r+.34,top+.29),(r+.12,top+.29),(r+.03,top+.24),(r,top+.14),
                       (r,1.04),(r-.065,.88),(r-.18,.8),(r-.56,.8),(.05,.8)]
            revolve('Reservoir' if donor else 'Microplate',(x,y,0),profile,'glass',88)
            deck(x,y,top-.32,r+.398,4.5,'poly')
            if j in (1,2):
                # Dry additional ports show the layout of the plate.
                ring((x,y,.02),r+.21,.15,'poly')
            if donor:
                ring((x,y,1.18),r+.455,.36,'steel')
                marks(x,y,2.3,r+.402,-1.97,1.22,7,1.2,'mark',.051)
    for y,depth,h in [(SOURCE,10.1,1.22),(9.,28.,.41)]:
        box('Carrier',(0,y,.07),(37.9,depth,.14),'alumina',.055)
        for sign in [-1,1]:
            box('Flange',(sign*18.52,y,h*.5),(1.05,depth,h),'ivory',.16)
            box('Flange',(0,y+sign*(depth*.5-.29),h*.5),(36.,.58,h),'ivory',.14)
    for sign in [-1,1]:
        box('Reservoir end',(sign*18.37,SOURCE,5.7),(.85,9.,10.92),'ivory',.21)
        box('Post',(sign*18.4,9.,3.6),(.8,27.,7.04),'poly',.21)
        box('Edge',(sign*18.68,9.,6.82),(.35,27.,.52),'poly',.12)
        box('Tick',(sign*18.38,SOURCE,9.85),(.91,9.08,.42),'blue',.06)

def modes(t):
    x = t*t*.25
    v,b = 1.,1.
    for i in range(1,20):
        b *= -x/(i*i)
        v += b
    return v

def pool(x,y,r,level,h1,h2,mat):
    p = [(.05,.82),(r-.19,.82),(r-.08,.91),(r-.018,1.06)]
    for a in np.linspace(r-.018,.008,35):
        h = level+h1*modes(3.831706*a/r)+h2*modes(7.015587*a/r)
        h += .195*math.exp((a-r)/.25)-.092/r
        p.append((a,h))
    revolve('Capillary surface',(x,y,0),p,mat,72)

def droplet(pos,volume,neck,mat):
    # Close the pendant cap onto a short ligament with an exact frustum integral.
    if volume<.03:
        return
    if volume<=1.:
        pendant(pos,volume,TIP,mat)
        return
    r = (volume*.75/PI)**(1./3.)
    load = min(1.,volume/21.)**1.8
    p = [(r*math.cos(t),r*(1+math.sin(t))) for t in np.linspace(-.499*PI,.66,28)]
    p += [(.63*r,1.77*r),(TIP*(1.-.71*neck),r*(1.83+.36*load+.51*neck)),
          (TIP*.94,r*(1.94+.49*load+.61*neck)),(TIP,r*(2.+.49*load+.61*neck))]
    geom = sum(PI*(b-a)*(u*u+u*v+v*v)/3 for (u,a),(v,b) in zip(p,p[1:]))
    p = [(u,(z-p[-1][1])*volume/geom) for u,z in p]
    revolve('Pendant',pos,p,mat,80)

def wells_frame(f,pose,state,cache):
    y,z = pose[:2]
    for i,s in enumerate(state):
        mat = str(i)
        x = (i-1.5)*PITCH
        pos = (x,y,z)
        pool(x,SOURCE,DONOR_R,DONOR-s[4]/DA,s[13],0.,mat)
        pool(x,0,WELL_R,FLOOR+INITIAL+s[5]/WA,s[9],s[11],mat if s[5]>0 else 'buffer')
        revolve('Transfer tip',pos,[(.723,0),(.79,.035),(.815,.22),(2.216,17.35),
            (2.39,18.15),(2.4,22.6),(2.15,22.6),(2.12,19.),(.62,0.)],'quartz',80,True)
        if s[0]>.012:
            h = column(s[0])
            b = TIP+TAPER*h-.012
            m = min(.12,h*.29)
            revolve('Aspirate',pos,[(.015,.008),(.608,.008),(b,h),(b*.95,h+m),
                    (b*.82,h+.27*m),(b*.47,h-.26*m),(.01,h-.42*m)],mat,80)
        for j in range(7):
            t = 3.+j*1.87
            marks(x,y,z+t,.827+.08178*t,-2.45,1.,1,.52 if j%3==0 else .96,'mark',.056)
        ring((x,y,z+16.87),2.27,.32,'poly')
        ring((x,y,z+17.94),2.51,.63,'steel',.11)
        ring((x,y,z+18.6),2.76,4.31,'graphite',.19)
        for j in range(6):
            ring((x,y,z+19.15+j*.48),2.83,.19,'edge',.062)
        ring((x,y,z+22.62),3.08,1.36,'steel',.14)
        droplet(pos,float(s[2]),float(s[3]),mat)
        for v,pz,vz,t0,t1 in cache['drops'][f,i]:
            if v>0 and t1<0:
                r = (float(v)*.75/PI)**(1./3.)
                p = [(r*math.cos(t),r*math.sin(t)) for t in np.linspace(-.499*PI,.499*PI,44)]
                revolve('Ballistic drop',(x,y,pz),p,mat,80)
    box('Head',(0,y,z+25.04),(37.4,9.21,2.3),'edge',.58)
    box('Piston manifold',(0,y,z+33.18),(38.,10.,13.99),'ivory',1.2)
    box('Seal',(0,y,z+26.45),(37.24,9.53,.81),'blue',.32)
    for sign in [-1,1]:
        box('Guide',(sign*15.,y,z+48.),(3.,5.,21.),'steel',.55)


def main(args):
    global moving
    case = args[0]
    path = Path(args[1]).resolve()
    start,end,size,samples = map(int,args[2:])
    (path/'frames').mkdir(parents=True,exist_ok=True)
    with np.load(path/'states.npz') as file:
        cache = dict(file)
    setup(size,samples,case)
    moving = True
    for f in (map(int,os.getenv('STILLS').split(',')) if os.getenv('STILLS') else range(start,end)):
        while dynamic:
            obj = dynamic.pop()
            data = obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.meshes.remove(data)
        SC.frame_set(f)
        pose = cache['pose'][f].astype(float)
        s = cache['state'][f].astype(float)
        (bridge_frame if case=='bridge' else wells_frame)(f,pose,s,cache)
        lens(f,pose,case)
        SC.render.filepath = str(path/'frames'/('%04d.png'%f))
        print('Rendering',SC.render.filepath,flush=True)
        bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    main(sys.argv[sys.argv.index('--')+1:])

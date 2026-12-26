"""Cycles macro photography of the computed toothpaste surface. Dimensions in mm."""
from pathlib import Path
import os, sys
from math import sin, cos, pi, sqrt
import bpy
from mathutils import Vector
import numpy as np

scene,out,first,last,width,samples=sys.argv[sys.argv.index('--')+1:]
assert scene=='paste'
out=Path(out)
(out/'frames').mkdir(exist_ok=True)
rng=np.random.default_rng(172)
bpy.ops.wm.read_factory_settings(use_empty=True)
S=bpy.context.scene
S.render.engine='CYCLES'
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.get_devices()
for dev in prefs.devices:
    dev.use=dev.type=='OPTIX'
assert any(d.use for d in prefs.devices)
S.cycles.device='GPU'
S.cycles.samples=int(samples)
S.cycles.use_denoising=True
S.cycles.denoiser='OPTIX'
S.cycles.max_bounces=4
S.cycles.diffuse_bounces=2
S.cycles.glossy_bounces=3
S.cycles.sample_clamp_indirect=3.
S.cycles.caustics_reflective=False
S.cycles.caustics_refractive=False
S.render.use_persistent_data=True
S.render.resolution_x=S.render.resolution_y=int(width)
S.render.resolution_percentage=100
S.render.image_settings.file_format='PNG'
S.render.image_settings.color_mode='RGB'
S.view_settings.view_transform='AgX'
S.view_settings.look='AgX - Medium High Contrast'
S.world=bpy.data.worlds.new('Skylight')
S.world.use_nodes=True
bg=S.world.node_tree.nodes['Background']
bg.inputs[0].default_value=(.72,.89,1.,1.)
bg.inputs[1].default_value=.265
U=.01
O=(0,0,0)
tau=2*pi

def obj(name,data,p=O,parent=None):
    o=bpy.data.objects.new(name,data)
    S.collection.objects.link(o)
    o.location=p
    o.parent=parent
    return o
root=obj('Millimetres',None)
root.scale=(U,)*3
M={}
def material(name,rgb,rough=.3,metal=0,coat=0,grain=None,trans=0):
    m=bpy.data.materials.new(name)
    M[name]=m
    m.use_nodes=True
    nt=m.node_tree
    bs=nt.nodes['Principled BSDF']
    for k,v in [('Base Color',(*rgb,1)),('Metallic',metal),('Roughness',rough),
                ('Coat Weight',coat),('Coat Roughness',.13)]:
        bs.inputs[k].default_value=v
    if grain:
        t=nt.nodes.new('ShaderNodeTexNoise')
        t.inputs['Scale'].default_value=grain[0]
        t.inputs['Detail'].default_value=2.
        nt.links.new(nt.nodes.new('ShaderNodeTexCoord').outputs['Object'],t.inputs[0])
        b=nt.nodes.new('ShaderNodeBump')
        b.inputs['Distance'].default_value=U*grain[1]
        b.inputs['Strength'].default_value=.38
        nt.links.new(t.outputs[0],b.inputs['Height'])
        nt.links.new(b.outputs['Normal'],bs.inputs['Normal'])
    if trans:
        tr=nt.nodes.new('ShaderNodeBsdfTranslucent')
        tr.inputs[0].default_value=(*rgb,1)
        mix=nt.nodes.new('ShaderNodeMixShader')
        mix.inputs[0].default_value=trans
        nt.links.new(bs.outputs[0],mix.inputs[1])
        nt.links.new(tr.outputs[0],mix.inputs[2])
        nt.links.new(mix.outputs[0],nt.nodes['Material Output'].inputs[0])
    return nt,bs

material('Opal',(.81,.89,.93),.2,coat=.4)
material('Enamel',(.88,.88,.844),.21,coat=.3)
material('Tile',(.18,.40,.418),.28,coat=.25)
material('Grout',(.53,.58,.56),.6)
material('Chrome',(.39,.435,.46),.19,1)
material('Silver',(.66,.72,.75),.27,.84,grain=(17,.003))
material('Graphite',(.047,.068,.085),.26,.78,grain=(22,.004))
material('Silicone',(.013,.023,.029),.45,grain=(18,.009))
material('Ultramarine',(.008,.054,.146),.23,coat=.44)
material('Lagoon',(.003,.255,.308),.29,coat=.2,grain=(14,.005))
material('Mint',(.03,.66,.61),.29,coat=.16)
material('PE',(.86,.87,.83),.31,coat=.14,grain=(11,.007))
material('Foil',(.93,.953,.94),.26,.08,.39,(4.5,.005))
for n,c in [('Snow',(.92,.975,1)),('Ice',(.47,.84,.898)),('Seafoam',(.09,.68,.657)),
            ('Ocean',(.018,.354,.50)),('Blue',(.012,.119,.24))]:
    material(n,c,.28,coat=.24,trans=.23)
nt,bs=material('Spearmint',(.9,.97,.925),.228,coat=.48,grain=(5,.012))
bs.inputs['Coat Roughness'].default_value=.106
bs.inputs['Subsurface Weight'].default_value=.17
bs.inputs['Subsurface Scale'].default_value=.36*U
bs.inputs['Subsurface Radius'].default_value=(.75,.93,1.)
attr=nt.nodes.new('ShaderNodeAttribute')
attr.attribute_name='dye'
ramp=nt.nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.interpolation='EASE'
a,b=ramp.color_ramp.elements
a.position=.32
a.color=(.88,.949,.913,1)
b.position=.562
b.color=(.003,.082,.43,1)
ramp.color_ramp.elements.new(.46).color=(.005,.415,.74,1)
nt.links.new(attr.outputs['Fac'],ramp.inputs[0])
nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])

def mesh(n,v,f,m,p=O,parent=root,smooth=True):
    d=bpy.data.meshes.new(n)
    d.from_pydata(v.tolist() if isinstance(v,np.ndarray) else v,[],
                  f.tolist() if isinstance(f,np.ndarray) else f)
    d.materials.append(M[m])
    d.update()
    if smooth:
        d.polygons.foreach_set('use_smooth',np.ones(len(d.polygons),np.bool_))
    return obj(n,d,p,parent)

def box(p,size,m,b=0,parent=root):
    x,y,z=np.array(size)*.5
    o=mesh(m,[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)],
           [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m,p,parent,False)
    if b:
        be=o.modifiers.new('Fillets','BEVEL')
        be.width=b
        be.segments=5
        be.harden_normals=True
        o.modifiers.new('Normals','WEIGHTED_NORMAL')
    return o

def wrap(rows,n):
    a=np.arange((rows-1)*n)
    b=np.where(a%n==n-1,a-n+1,a+1)
    return np.column_stack((a,b,b+n,a+n))

def turn(p,rz,m,parent=root,n=96):
    a=np.arange(n)*tau/n
    r,z=np.asarray(rz).T[:,:,None]
    v=np.stack([r*np.cos(a),r*np.sin(a),z+np.zeros((len(z),n))],-1)
    return mesh(m,v.reshape(-1,3),wrap(len(rz),n),m,p,parent)

def drum(p,r,h,m,parent=root,b=.1,n=64):
    b=min(b,.45*h,.45*r)
    t=h*.5
    return turn(p,[(0,-t),(r-b,-t),(r-.29*b,.29*b-t),(r,b-t),
                   (r,t-b),(r-.29*b,t-.29*b),(r-b,t),(0,t)],m,parent,n)
def pigment(o,value):
    a=o.data.attributes.new('dye','FLOAT','POINT')
    a.data.foreach_set('value',np.ascontiguousarray(value,dtype=np.float32))

# Oval basin with a rolled rim, flush drain and a monobloc mixer.
def bathroom():
    bowl=turn((0,-50,-58),[(0,-146),(74,-146),(158,-128),(190,-79),(204,-10),
                 (203,-3),(200,0),(197,0),(193,-2),(191,-8),(188,-41),(176,-75),
                 (163,-99),(136,-114),(90,-122),(38,-128),(0,-129)],'Opal',n=160)
    bowl.scale.x=1.28
    box((0,252,-91),(1100,230,74),'Enamel',5)
    drum((0,-50,-184),32,8,'Chrome',b=2)
    mixer=obj('Basin fixture',None,(121,178,-55),root)
    mixer.rotation_euler.z=-.48
    p=O
    turn(p,[(0,0),(24,0),(24,2),(23,3),(19,3),(18,4),(18,68),(17,70),(15,70),(15,73),
            (18,73),(18,93),(16,96),(0,96)],'Chrome',mixer)
    box((0,-25,92),(32,88,8),'Chrome',3.95,mixer)
    box((0,-47,63),(32,116,18),'Chrome',7,mixer).rotation_euler.x=-.07
    drum((0,-90,50),12,9,'Chrome',mixer,b=1.)
    drum((0,-90,45.5),10,1,'Graphite',mixer)
    box((0,358,25),(1200,24,510),'Grout')
    for j in range(-4,5):
        for i in range(-2,3):
            box((116*j,341,102*i),(114.7,9,100.7),'Tile',2.4)

# Cross sections normal to handle X, a rounded head blends into the waisted neck.
def brush():
    profile=np.array([(-15.7,.01,.01),(-15.62,1.5,.5),(-15.35,2.66,.93),(-14.8,3.95,1.43),
        (-13.8,5.06,1.87),(-12.55,5.68,2.08),(-10,5.93,2.14),(-7,5.98,2.14),
        (6,5.96,2.14),(10.8,5.76,2.14),(12.8,5.51,2.14),(14.3,4.98,2.08),
        (16.9,4.14,1.83),(20,3.55,1.65),(24,3.45,1.62),(29,3.74,1.8),
        (38,4.88,2.4),(56,6.8,3.5),(84,7.25,5.2),(132,6.3,4.9),(168,3.8,2),(171,.01,.01)])
    n=96
    a=np.arange(n)*tau/n
    def layer(m,shift,sy,sz,k):
        x,y,z=profile.T[:,:,None]
        x=(x+.7)*(1 if m=='Opal' else .972)-.7
        t=x+np.zeros_like(a)
        e=np.where(x<14,.505,.747)
        side=np.sign(np.cos(a))*np.abs(np.cos(a))**e
        up=np.sign(np.sin(a))*np.abs(np.sin(a))**e
        bend=-11.64-1.31*np.exp(-((t-28)/12)**2)
        h=bend+(shift+k*np.cos((x+2)*.254))*np.minimum(z/2,1)+sz*z*up
        v=np.stack((t,y*sy*side,h),-1)
        o=mesh('Co-mold '+m,v.reshape(-1,3),wrap(len(x),n),m)
        sub=o.modifiers.new('Mould polish','SUBSURF')
        sub.render_levels=2
    layer('Opal',0,1.,1.,0)
    layer('Lagoon',-1.26,1.008,.646,.35)
    layer('Mint',-1.77,.96,.456,.32)
    # Elastomer ribs start on the underside of the grip.
    for i in range(6):
        x=19+1.56*i
        o=box((x,0,-14.06),(.78,6.59,2.05),'Lagoon',.385)
        o.rotation_euler.y=-.27
    # Each bundle has a slightly different splay. Rounded fibre tips meet
    # the simulated support, with a soft, wavy trim outside the contact patch.
    bundles={k:[] for k in ['Snow','Ice','Seafoam','Ocean','Blue']}
    for i in range(-6,7):
        for j in range(-2,3):
            if abs(i)==6 and abs(j)==2:
                continue
            x,y=2.043*i,2.03*j
            if abs(j)==2:
                x+=.19*np.sign(i)*cos(i*.84)
                y+=.13*np.sign(j)*cos(i*1.05)
            shade=('Seafoam' if abs(i)<=1 else 'Snow')
            if abs(j)==2:
                shade=['Ice','Ice','Snow','Seafoam','Seafoam','Ocean'][abs(i)]
            if abs(i)>=5:
                shade='Ocean' if abs(i)==5 else 'Blue'
            drift=rng.normal(0,.032,2)
            for h in range(56):
                r=.861*sqrt(h/55.)
                ph=2.39996*h+rng.normal(0,.026)
                u,v=r*cos(ph),r*sin(ph)
                dx,dy=rng.normal(0,.044,2)+drift
                xy=np.array((x+u,y+v))
                lean=np.array((dx+.207*u+.039*i,dy+.202*v+.036*j))
                z=rng.normal(.218,.085)
                if abs(j)==2:
                    z+=.029+.216*cos(.96*i)+.113*abs(v)
                if abs(i)==6:
                    z+=.21+.244*u*np.sign(i)
                bundles[shade].append([*xy,*lean,z,rng.uniform(.092,.107)])
    for m,fibres in bundles.items():
        n=8
        x,y,u,v,z,r=np.asarray(fibres).T[:,:,None,None]
        a=np.arange(n)*tau/n
        s=np.array([0,.48,.85,1,1,1])[None,:,None]
        tip=np.array([0,0,0,.092,.031,0])[None,:,None]
        w=r*np.array([1.,1.,.968,.915,.66,.24])[None,:,None]
        lean=s*(.35+.65*s)
        vv=np.stack((x+lean*u+w*np.cos(a),y+lean*v+w*np.sin(a),
                     -10.38*(1.-s)+s*z-tip+np.zeros_like(a)),-1)
        faces=wrap(6,n)
        faces=np.vstack([faces,[[5*n+i for i in [0,1,2,3]],[5*n+i for i in [0,3,4,7]],[5*n+i for i in [4,5,6,7]]]])
        faces=faces[None]+6*n*np.arange(len(fibres))[:,None,None]
        mesh('End rounded nylon '+m,vv.reshape(-1,3),faces.reshape(-1,4),m)

head=obj('Extruder',None,O,root)
jaws={}
def extruder():
    turn(O,[(2.25,.23),(2.25,.08),(2.32,0),(3.2,0),(3.34,.05),(3.42,.19),
            (3.42,5.48),(3.57,5.6),(4.02,5.69),(4.13,5.84),(4.13,6.44),(3.66,6.58),
            (2.25,6.58),(2.25,.23)],'PE',head,128)
    drum((0,0,6.5),4.17,.34,'Lagoon',head)
    # A real external screw, with a lead-in at each end of the helix.
    phase=np.linspace(0.,tau*3.77,490)[:,None]
    amp=np.minimum(1,np.minimum(phase,phase[-1]-phase))
    rad=3.356+amp*np.array([0,.15,.42,.49,.49,.42,.15,0])
    z=.61+1.18*phase/tau+np.array([-.32,-.257,-.139,-.077,.077,.139,.257,.32])
    v=np.stack((rad*np.cos(phase),rad*np.sin(phase),z),-1)
    a=(np.arange(len(phase)-1)[:,None]*8+np.arange(7)).ravel()
    mesh('Thread',v.reshape(-1,3),np.column_stack((a,a+8,a+9,a+1)),'PE',O,head)
    # Fill the recess inside the bore, behind the simulated free surface.
    cap=turn(O,[(r,.12) for r in np.linspace(0,2.26,34)],'Spearmint',head)
    x,y=np.array([(v.co.x,v.co.y) for v in cap.data.vertices]).T
    pigment(cap,np.maximum(np.exp(-((x+1.29)**2+(abs(y)-1.52)**2)/.20),
                           np.exp(-((x-.75)**2+(abs(y)-1.84)**2)/.19)))
    turn(O,[(3.58,6.54),(4.14,6.66),(4.67,7.04),(6.5,8.68),(6.87,9.06),
            (7,9.52),(7,10.42)],'PE',head,128)
    drum((0,0,9.9),7.032,.66,'Ultramarine',head)
    drum((0,0,10.37),7.04,.19,'Silver',head)
    for side in [-1,1]:
        j=obj('Driven jaw',None,O,head)
        jaws[side]=j
        box((side*.68,0,21),(1.36,9,10),'Silicone',.59,j)
        box((side*1.9,0,21),(1.43,9.63,10.32),'Silver',.51,j)
        box((side*4.39,0,27.65),(4.04,10.48,23.4),'Graphite',.97,j)
        box((side*5.55,0,39.8),(6.36,12,13.9),'Silver',1.02,j)
        box((side*4.39,-5.217,24.3),(.72,.104,6.02),'Silicone',.046,j)
        box((side*4.39,-5.286,24.9),(.51,.124,4.43),'Mint',.06,j)
        for z in [18.46,30.36]:
            for rad,m,y,n in [(1.31,'Silicone',-5.19,48),(1.09,'Silver',-5.28,48),(.58,'Graphite',-5.34,6)]:
                drum((side*4.36,y,z),rad,.17,m,j,.06,n).rotation_euler.x=pi/2
        for z in np.arange(17,26,.8):
            box((side*.7,-4.5,z),(.56,.09,.26),'Silicone',.04,j)
    return None

def shell(d):
    n=144
    a=np.arange(n)[None,:]*tau/n
    # Follow each ink boundary with a ring of vertices for a clean edge.
    q=np.r_[10.42,11.83,12.24,13.1,13.4,np.linspace(13.72,31,123),np.linspace(32,62,31)][:,None]
    shift=np.where(q==10.42,0,np.clip((15.5-q)/1.78,0,1))
    z=q-shift*(1.04*np.cos(a)-.25*np.sin(2*a))
    # Same elliptical sections and cosine transitions as the chamber balance.
    crush=d*.5*(1+np.cos(pi*np.clip((abs(z-21)-5)/5,0.,1.)))
    seal=np.clip((z-34)/28,0,1)**1.4
    x=(7-crush-6.81*seal)*np.cos(a)
    y=(7+.45*crush+3.8*seal)*np.sin(a)
    v=np.stack((x,y,z+np.zeros_like(x)),-1)
    o=mesh('Laminate',v.reshape(-1,3),wrap(len(z),n),'Foil',O,head)
    for label in ['Lagoon','Mint','Ultramarine','Silver']:
        o.data.materials.append(M[label])
    # Sloped screen-printed bands running around the tube.
    q=q[:-1]+np.zeros_like(a)
    mask=np.select([q<11.83,q<12.24,q<13.1,q<13.4,q<13.72,q>29],
                   [3,2,1,0,4,1],0)
    o.data.polygons.foreach_set('material_index',mask.astype(np.int32).ravel())
    for side,j in jaws.items():
        j.location.x=side*(7-d)
    return o

def area(p,aim,size,flux,color):
    l=bpy.data.lights.new('Window','AREA')
    l.shape='RECTANGLE'
    l.size,l.size_y=U*size[0],U*size[1]
    l.energy=flux*U*U
    l.color=color
    o=obj('Window',l,Vector(p)*U)
    o.rotation_euler=(Vector(aim)*U-o.location).to_track_quat('-Z','Y').to_euler()

def setup():
    c=bpy.data.cameras.new('Macro')
    S.camera=obj('Camera',c)
    c.lens=85.
    c.clip_start=.02
    c.clip_end=60.
    c.dof.use_dof=True
    c.dof.aperture_blades=9
    area((-95,-68,112),O,(65,146),488000,(1.,.936,.85))
    area((16,92,79),O,(117,24),438000,(.68,.873,1.))
    area((95,-58,38),O,(20,122),115000,(.79,.95,1.))
    area((-195,112,152),(20,174,-25),(89,200),648000,(.94,.992,1.))
    # Negative fill on the rear side gives the polished metal a dark contour.
    box((242,35,14),(3,167,280),'Graphite')
    bathroom()
    brush()
    extruder()

def smooth(t,lo,hi):
    t=np.clip((t-lo)/(hi-lo),0.,1.)
    return t*t*(3-2*t)

def shot(frame):
    c=S.camera
    a=smooth(frame,0,99)
    b=smooth(frame,101,143)
    span=64-19*a-8*b
    az=-.398+.24*a-.16*b
    el=.19+.053*a+.2*b
    aim=Vector((-3.1+4.3*a-.81*b,0,11.55-7.21*a-4.84*b))
    dist=span*c.data.lens/36.
    ray=Vector((cos(el)*sin(az),-cos(el)*cos(az),sin(el)))
    c.location=(aim+ray*dist)*U
    c.rotation_euler=(-ray).to_track_quat('-Z','Y').to_euler()
    c.data.dof.focus_distance=U*(dist-1.02)
    c.data.dof.aperture_fstop=1.97+.61*a+1.1*b

setup()
frames=range(int(first),int(last))
if os.environ.get('STILLS'):
    frames=list(map(int,os.environ['STILLS'].split(',')))
moving=[]
for frame in frames:
    for o in moving:
        data=o.data
        bpy.data.objects.remove(o,do_unlink=True)
        bpy.data.meshes.remove(data)
    moving.clear()
    with np.load(out/f'{frame:04d}.npz') as data:
        x,y,z,d=data['pose']
        head.location=(x,y,z)
        moving.append(shell(d))
        v,f=data['verts'],data['faces']
        if len(f):
            paste=mesh('Reconstructed free surface',v,f,'Spearmint')
            pigment(paste,data['dye'])
            moving.append(paste)
    shot(frame)
    S.render.filepath=str(out/'frames'/f'{frame:04d}.png')
    bpy.ops.render.render(write_still=True)

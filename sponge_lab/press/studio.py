from pathlib import Path
import sys,math
import bpy, numpy as np
from mathutils import Vector
from math import pi,sin,cos
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='CYCLES'
import os
if os.getenv("PHYSSTUDIO_CPU") == "1":
    s.cycles.device = "CPU"
    s.cycles.denoiser = "OPENIMAGEDENOISE"
else:
    cy = bpy.context.preferences.addons["cycles"].preferences
    cy.compute_device_type = "OPTIX"
    cy.get_devices()
    for dev in cy.devices:
        dev.use = dev.type == "OPTIX"
    if not any(dev.use for dev in cy.devices):
        raise RuntimeError("No OptiX device available")
    s.cycles.device = "GPU"
    s.cycles.denoiser = "OPTIX"
s.cycles.use_denoising=True
s.cycles.use_animated_seed=False
s.cycles.max_bounces=14
s.cycles.transmission_bounces=12
s.cycles.transparent_max_bounces=8
s.cycles.glossy_bounces=4
s.cycles.diffuse_bounces=2
s.cycles.sample_clamp_indirect=3.
s.cycles.use_adaptive_sampling=False
s.render.use_persistent_data=True
s.render.image_settings.file_format='PNG'
s.render.image_settings.color_mode='RGB'
s.render.image_settings.compression=9
s.view_settings.view_transform='AgX'
s.view_settings.exposure=-.58
s.view_settings.look='AgX - Medium High Contrast'
s.render.fps=24
sim,folder,res,samples,sequence=sys.argv[sys.argv.index('--')+1:]
out=Path(folder)
out.mkdir(parents=True,exist_ok=True)
s.cycles.samples=int(samples)
s.render.resolution_x=s.render.resolution_y=int(res)
s.render.resolution_percentage=100
dat=np.load(Path(sim)/'motion.npz')
pad,wet,levels,jets,bubbles,hits,basin,size,pose=[dat[k] for k in ('nodes','wet','ledger','flux','air','impacts','basin','size','pose')]
roller=Path(sim).name=='roller'
A,B,R,C,floor=basin
L,W=size
def material(name,color,rough=.4,metal=0,trans=0,ior=1.46):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    b=m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value=(*color,1)
    b.inputs['Roughness'].default_value=rough
    b.inputs['Metallic'].default_value=metal
    b.inputs['Transmission Weight'].default_value=trans
    b.inputs['IOR'].default_value=ior
    return m
def graph(m):
    return m.node_tree.nodes.new,m.node_tree.links.new,m.node_tree.nodes['Principled BSDF']
def ramp(new,link,p,entries):
    a=new('ShaderNodeValToRGB')
    r=a.color_ramp
    r.elements.remove(r.elements[1])
    for i,(pos,c) in enumerate(entries):
        k=r.elements.new(pos) if i else r.elements[0]
        k.position=pos
        k.color=(*c,1)
    link(p,a.inputs[0])
    return a.outputs[0]
def noise(new,link,coord,scale,detail):
    n=new('ShaderNodeTexNoise')
    link(coord,n.inputs['Vector'])
    n.inputs['Scale'].default_value=scale
    n.inputs['Detail'].default_value=detail
    return n.outputs[0]
def bump(new,link,x,d,h,normal=None):
    b=new('ShaderNodeBump')
    b.inputs['Distance'].default_value=d
    b.inputs['Strength'].default_value=h
    link(x,b.inputs['Height'])
    if normal:link(normal,b.inputs['Normal'])
    return b.outputs[0]
def mesh(name,pts,faces,m,smooth=True,shadow=True):
    me=bpy.data.meshes.new(name)
    me.from_pydata(pts,[],faces)
    me.update()
    if smooth:me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),dtype=bool))
    obj=bpy.data.objects.new(name,me)
    s.collection.objects.link(obj)
    obj.visible_shadow=shadow
    me.materials.append(m)
    return obj
def box(center,size,m,r=.1):
    bpy.ops.mesh.primitive_cube_add(size=1,location=center)
    o=bpy.context.object
    o.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    o.data.materials.append(m)
    if r:
        b=o.modifiers.new('fillet','BEVEL')
        b.width=r
        b.segments=6
        b.harden_normals=True
    return o
def grid(n,m,wrap=False):
    i,j=np.mgrid[:n-1,:m if wrap else m-1]
    a=i*m+j
    b=i*m+(j+1)%m
    return np.c_[a.ravel(),(a+m).ravel(),(b+m).ravel(),b.ravel()]
def area(pos,power,size,sy,color):
    data=bpy.data.lights.new('softbox','AREA')
    data.energy=power
    data.shape='RECTANGLE'
    data.size=size
    data.size_y=sy
    data.color=color
    o=bpy.data.objects.new('softbox',data)
    s.collection.objects.link(o)
    o.location=pos
    o.rotation_euler=(Vector((1,0,2))-Vector(pos)).to_track_quat('-Z','Y').to_euler()
s.world=bpy.data.worlds.new('daylight')
s.world.use_nodes=True
s.world.node_tree.nodes['Background'].inputs[0].default_value=(.48,.62,.8,1)
s.world.node_tree.nodes['Background'].inputs[1].default_value=.47
area((-24,-12,31),15700,25,19,(1,.933,.87))
area((-18,21,23),23000,14,22,(.89,.94,1.))
area((29,-6,17),3700,8,22,(1,.97,.93))
area((27,12,33),8300,9,23,(.97,.99,1.))
bpy.ops.object.camera_add()
cam=s.camera=bpy.context.object
cam.data.lens=56.
cam.data.clip_end=630
cam.data.dof.use_dof=True
cam.data.dof.aperture_fstop=.132
# Fine, elongated maple grain on a satin work surface.
wood=material('Ash',(.5,.38,.24),.456)
new,link,b=graph(wood)
tex=new('ShaderNodeTexCoord')
scale=new('ShaderNodeVectorMath')
scale.operation='MULTIPLY'
scale.inputs[1].default_value=(.086,.82,.61)
link(tex.outputs['Object'],scale.inputs[0])
grain=noise(new,link,scale.outputs[0],1.25,5.)
color=ramp(new,link,grain,[(.26,(.23,.145,.073)),(.48,(.444,.29,.163)),(.6,(.528,.359,.191)),(.73,(.45,.26,.137))])
fiber=noise(new,link,tex.outputs['Object'],11.,3.)
micro=new('ShaderNodeMixRGB')
micro.blend_type='MULTIPLY'
micro.inputs[0].default_value=.225
link(color,micro.inputs[1])
link(fiber,micro.inputs[2])
link(micro.outputs[0],b.inputs[0])
link(bump(new,link,grain,.025,.47,bump(new,link,fiber,.012,.33)),b.inputs['Normal'])
stone=material('Limestone',(.53,.5,.44),.47)
new,link,b=graph(stone)
p=new('ShaderNodeTexCoord').outputs['Object']
a=noise(new,link,p,8.,4)
n=noise(new,link,p,.28,4)
link(ramp(new,link,a,[(.18,(.26,.22,.18)),(.52,(.48,.465,.41)),(.88,(.62,.61,.52))]),b.inputs[0])
link(bump(new,link,a,.017,.47,bump(new,link,n,.043,.28)),b.inputs['Normal'])
box((0,0,-1.05),(750,750,2.1),stone if roller else wood,.8)
plaster=material('Plaster',(.504,.51,.455),.768)
new,link,b=graph(plaster)
a=noise(new,link,new('ShaderNodeTexCoord').outputs['Object'],.094,3.)
link(ramp(new,link,a,[(.18,(.36,.35,.32)),(.52,(.415,.402,.379)),(.88,(.51,.485,.457))]),b.inputs[0])
box((0,45,50),(750,4,155),plaster,0)
box((0,42.85,1.35),(250,.51,2.75),plaster,.11)
box((0,42.54,1.01),(250,.24,1.99),plaster,.09)
area((-39,17,24),9900,29,27,(.94,.96,1.))
# Refractive, rolled beaker lip, a drawn pour spout and fired enamel scale.
glass=material('Borosilicate',(.94,.98,1),.027,0,1,1.46)
fluid=material('Water',(.974,.995,1.),.014,0,1.,1.333)
stream=material('Running water',(.974,.995,1.),.014,0,1.,1.333)
for liquid in (stream,fluid):
    new,link,b=graph(liquid)
    tint=new('ShaderNodeVolumeAbsorption')
    tint.inputs['Color'].default_value=(.183,.697,.777,1.)
    tint.inputs['Density'].default_value=.042
    link(tint.outputs[0],liquid.node_tree.nodes['Material Output'].inputs[1])
enameled=material('Enamel',(.003,.008,.013),.47)
white=material('porcelain',(.83,.91,.95),.24,.25)
metal=material('Anodized blue',(.031,.092,.128),.25,.48)
rubber=material('rubber',(.013,.022,.031),.59)
silver=material('stainless',(.52,.65,.72),.21,.91)
def card(name,pos,target,size,radiance):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    new,link,b=graph(m)
    em=new('ShaderNodeEmission')
    em.inputs[0].default_value=(1.,.988,.964,1.)
    em.inputs[1].default_value=radiance
    link(em.outputs[0],m.node_tree.nodes['Material Output'].inputs[0])
    o=box(pos,(size[0],size[1],.018),m,0.)
    o.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('Z','Y').to_euler()
    for mode in ['camera','diffuse','shadow','volume_scatter','transmission']:
        setattr(o,'visible_'+mode,False)
    m.cycles.emission_sampling='NONE'
card('strip left',(-19,17,21),(-6,0,0),(2.6,39),11.)
card('Flag left',(-8,17,11),(-4,0,0),(10,36),.031)
card('rim',(2,21,12),(-2,0,0),(2.1,36),14.)
card('black',(-4,15,5),(14,0,5),(9,25),.12)
card('right',(27,10,10),(14,0,5),(4.8,32),10.)
card('right flag',(22,17,11),(14,0,5),(8,32),.16)
card('top light',(18,18,19),(14,0,9),(2.3,29),12.)
def shadow(m,weight):
    new,link,b=graph(m)
    ray=new('ShaderNodeLightPath')
    trans=new('ShaderNodeBsdfTransparent')
    trans.inputs[0].default_value=(*weight,1.)
    mix=new('ShaderNodeMixShader')
    link(ray.outputs['Is Shadow Ray'],mix.inputs[0])
    link(b.outputs[0],mix.inputs[1])
    link(trans.outputs[0],mix.inputs[2])
    link(mix.outputs[0],m.node_tree.nodes['Material Output'].inputs['Surface'])
shadow(glass,(.84,.89,.93))
shadow(fluid,(.842,.89,.927))
# Foam shading in material coordinates anchored at rest.
foam=material('Cellulose',(.95,.59,.044),.56)
new,link,b=graph(foam)
attr=new('ShaderNodeAttribute')
attr.attribute_name='rest'
p=attr.outputs['Vector']
def pores(scale,width):
    a=new('ShaderNodeTexVoronoi')
    a.inputs['Scale'].default_value=scale
    link(p,a.inputs['Vector'])
    return ramp(new,link,a.outputs[0],[(width*.15,(.027,)*3),(width*.72,(.27,)*3),(width,(1.,)*3)])
pore=pores(2.8,.3)
fine=pores(9.7,.38)
no=noise(new,link,p,21,3)
u=bump(new,link,no,.13,.63)
u=bump(new,link,fine,.17,.64,u)
link(bump(new,link,pore,.3,.97,u),b.inputs['Normal'])
att=new('ShaderNodeAttribute')
att.attribute_name='moisture'
sat=att.outputs['Fac']
def noisy(a,b,f):
    h=new('ShaderNodeMath');h.operation='MULTIPLY_ADD'
    link(b,h.inputs[0]);h.inputs[1].default_value=f;link(a,h.inputs[2])
    return h.outputs[0]
dest=noisy(sat,noise(new,link,p,1.98,2),.13)
wetcol=ramp(new,link,dest,[(.096,(.998,.778,.269)),(.71,(.775,.422,.061)),(.97,(.611,.244,.024))] if not roller else [(.15,(.96,.555,.13)),(.4,(.94,.445,.068)),(.98,(.573,.222,.03))])
def mult(a,b,amount):
    h=new('ShaderNodeMixRGB')
    h.blend_type='MULTIPLY'
    h.inputs[0].default_value=amount
    link(a,h.inputs[1]);link(b,h.inputs[2])
    return h.outputs[0]
link(mult(mult(mult(wetcol,pore,.967),fine,.77),no,.35),b.inputs[0])
link(ramp(new,link,dest,[(.26,(.78,)*3),(.56,(.275,)*3)]),b.inputs['Roughness'])
link(ramp(new,link,dest,[(.18,(0.,)*3),(.85,(.39,)*3)]),b.inputs['Coat Weight'])
b.inputs['Coat Roughness'].default_value=.18
link(u,b.inputs['Coat Normal'])
def objpad(low,high,r,m):
    verts=[]
    fs=[]
    for axis in range(3):
        for sign in (-1,1):
            dim=np.array([L,W,high-low])
            n1,n2=(axis+1)%3,(axis+2)%3
            a,b=int(dim[n1]*17)+1,int(dim[n2]*17)+1
            t=np.zeros((a,b,3))
            t[:,:,axis]=sign
            t[:,:,n1]=np.linspace(-1,1,a)[:,None]
            t[:,:,n2]=np.linspace(-1,1,b)[None,:]
            t=t.reshape(-1,3)*dim*.5
            inside=np.clip(t,-dim/2+r,dim/2-r)
            diff=t-inside
            t=inside+diff/np.linalg.norm(diff,axis=-1,keepdims=True)*r
            t[:,2]+=(low+high)/2
            fs.extend(grid(a,b)[:,::sign]+len(verts))
            verts.extend(t)
    v=np.array(verts)
    obj=mesh(m.name,v,fs,m)
    obj.data.attributes.new(name='rest',type='FLOAT_VECTOR',domain='POINT').data.foreach_set('vector',v.astype('f').ravel())
    obj.data.attributes.new(name='moisture',type='FLOAT',domain='POINT')
    pos=(v[:,:2]/[L,W]+.5)*[40,24]
    lo=np.minimum(pos.astype(int),[39,23])
    w=pos-lo
    picks=[]
    for di in np.ndindex((2,2)):
        picks.append((tuple((lo+di).T),np.where(di,w,1-w).prod(axis=1)))
    return obj,picks,v
padobj,coeff,mat=objpad(-2.,2.,.274,foam)
# A pressed glass tank with radiused corners and a rolled rim.
def rect(a,b,r,n):
    t=np.arange(n)*2*pi/n
    x,y=a*np.cos(t),b*np.sin(t)
    m=np.maximum(abs(x)/a,abs(y)/b)
    x/=m;y/=m
    u,v=np.minimum(abs(x),a-r)*np.sign(x),np.minimum(abs(y),b-r)*np.sign(y)
    d=np.hypot(x-u,y-v)
    return np.c_[C+u+(x-u)*r/d,v+(y-v)*r/d]
def tank():
    z=1.881 if roller else 4.52
    g=[]
    for offset,h in [(-.6,.078),(.09,.078),(.2,.142),(.236,.28),(.236,z-.123),(.252,z-.054),(.221,z+.024),(.165,z+.064),(.053,z+.041),(.012,z),(.0,z-.107),(.0,floor+.14),(-.033,floor+.04),(-.09,floor),(-.423,floor)]:
        xy=rect(A+offset,B+offset,R+offset,288)
        g.append(np.c_[xy,np.full(len(xy),h)])
    faces=list(grid(len(g),288,True)[:,::-1])
    faces+= [np.arange(288)[::-1],np.arange(288)+288*(len(g)-1)]
    o=mesh('Vessel',np.concatenate(g),faces,glass,True,True)
    for f in o.data.polygons[-2:]:f.use_smooth=False
    for sign in (-1.,1.):
        box((C+sign*(A-.97),0,.046),(.59,B*1.67,.094),rubber,.04)
    for i in range(1,8 if not roller else 4):
        z=floor+i*.5
        x=C+A-1.72
        box((x,-B-.237,z),(.61 if i%2==0 else .32,.017,.021),enameled,.008)
        if i%2==0:
            bpy.ops.object.text_add(location=(x-.53,-B-.248,z),rotation=(pi/2,0,0))
            o=bpy.context.object
            o.data.body=str(i*5)
            o.data.size=.187
            o.data.align_x='CENTER';o.data.align_y='CENTER'
            o.data.materials.append(enameled)
tank()
# Slender waves excited by displacement and drop impacts.
n=284
xy=rect(A-.005,B-.005,R-.005,n)
uv=np.linspace(.001,1.,88)[:,None,None]* (xy[None,:,:]-[C,0])+[C,0]
fs=list(grid(len(uv),n,True))
end=len(uv)*n
fs.extend(grid(2,n,True)+end-n)
fs.append(np.arange(n)[::-1]+end)
fs.append(np.arange(n))
water=mesh('Bath',np.zeros((end+n,3)),fs,fluid)
for poly in water.data.polygons[-(n+2):]:poly.use_smooth=False
flat_x,flat_y=uv.reshape(-1,2).T
x,y=flat_x,flat_y
wall=np.maximum(0,np.minimum(A-abs(x-C),B-abs(y)))
edge=np.maximum(abs(x)-5,abs(y)-4)
def surface(f):
    x,y=flat_x,flat_y
    t=levels[f,0];z=levels[f,4]
    dif=np.diff(levels[max(0,f-19):f+1,4])
    speed=np.dot(dif,np.exp(-.23*np.arange(len(dif))[::-1]))
    w=.051*np.exp(-10.*wall)
    w+=speed*(.13*np.sin(7*edge-26*t)+.047*np.sin(7*wall-29*t))
    if z>pad[f,0,0,2]:w+=.054*np.exp(-16.*abs(edge))
    arrivals=hits[(hits[:,0]<=t)&(hits[:,0]>t-.58)]
    # Aggregate each outlet's impact impulse in time bins.
    for p in np.arange(0,.56,.067):
        group=arrivals[(t-arrivals[:,0]>=p)&(t-arrivals[:,0]<p+.067)]
        for i in (-2,0,2):
            rows=group[np.abs(group[:,2]-i)<1]
            if len(rows)==0:continue
            vol=rows[:,3].sum()
            a,u,v=np.average(rows[:,:3],weights=rows[:,3],axis=0)
            age=t-a
            r=np.hypot(x-u,y-v)
            w+=min(.115,.36*vol)*np.sin(9*r-66*age)*np.exp(-2.8*age-1.4*(r-9.*age)**2)
    pts=np.vstack([np.c_[x,y,np.maximum(floor+.012,z+w)],np.c_[xy,np.full(n,floor+.008)]])
    water.data.vertices.foreach_set('co',pts.astype('f').ravel())
    water.data.update()
def cylinder(center,r,h,m,axis='Z',fillet=.03):
    bpy.ops.mesh.primitive_cylinder_add(vertices=96,radius=r,depth=h,location=center,rotation=(pi/2 if axis=='Y' else 0,pi/2 if axis=='X' else 0,0))
    o=bpy.context.object
    o.data.materials.append(m)
    for poly in o.data.polygons:poly.use_smooth=len(poly.vertices)==4
    b=o.modifiers.new('fillet','BEVEL');b.width=fillet;b.segments=4;b.harden_normals=True
    return o
def parent(name):
    p=bpy.data.objects.new(name,None)
    s.collection.objects.link(p)
    return p
if not roller:
    head=parent('Piston')
    box((0,0,.124),(9.84,7.85,.273),rubber,.119).parent=head
    box((0,0,.391),(9.88,7.85,.39),silver,.157).parent=head
    box((0,0,.641),(9.32,7.23,.251),metal,.122).parent=head
    for i in (-1,1):
        for j in (-1,1):
            cylinder((i*4,j*2.88,.785),.206,.101,silver).parent=head
            cylinder((i*4,j*2.88,.847),.081,.011,rubber).parent=head
        for r,z,h,m in [(1.01,.86,.32,silver),(.848,1.11,.27,metal),(.667,1.278,.128,rubber),(.511,8.11,13.62,silver),(.82,9.05,6.57,white)]:
            cylinder((i*2.16,0,z),r,h,m).parent=head
else:
    rolls=[]
    sleeve=material('Nitrile',(.046,.092,.101),.41,.136)
    new,link,b=graph(sleeve)
    nn=noise(new,link,new('ShaderNodeTexCoord').outputs['Object'],18.,3)
    link(bump(new,link,nn,.011,.54),b.inputs['Normal'])
    box((0,6.38,6.91),(3.44,1.54,13.82),metal,.33)
    box((0,6.41,.25),(6.12,2.14,.5),silver,.17)
    for i in (-1,1):
        z=7.25+i*2.89
        wheel=parent('Roller')
        wheel.location.z=z
        rolls.append((wheel,i))
        for r,y,d,m in [(2.35,0,7.54,sleeve),(2.13,-3.79,.11,silver),(1.77,-3.86,.1,metal),(.97,-3.94,.16,silver),(.7,-4.04,.127,rubber),(.48,-4.137,.098,silver),(.74,4.77,2.13,silver)]:
            cylinder((0,y,0),r,d,m,'Y',min(.075,d*.28)).parent=wheel
        for j in range(6):
            th=j*pi/3
            u=1.36*sin(th);v=1.36*cos(th)
            cylinder((u,-3.941,v),.131,.115,silver,'Y').parent=wheel
            cylinder((u,-4.001,v),.069,.014,rubber,'Y').parent=wheel
        box((0,-3.93,1.54),(.14,.06,.4),white,.025).parent=wheel
        for side in [-1,1]:
            y=side*2.45
            box((i*9.45,y,5.07),(12.98,.362,.36),silver,.149)
            box((i*14.61,y,2.48),(.74,.772,4.98),metal,.119)
            box((i*14.61,y,.116),(1.36,1.67,.232),rubber,.094)
import ctypes as ct
library=ct.CDLL(str((out/'liquid.so').absolute()))
library.liquid.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
library.liquid.restype=None
def drops(f):
    rows=jets[jets[:,0]==f]
    if not len(rows):return
    cloud=[]
    for side in range(6):
        prev=None
        for point in rows[rows[:,1]==side]:
            p=point[2:5].copy()
            speed=np.linalg.norm(point[5:8])
            cap=(point[8]*.75/pi)**(1/3)
            radius=min(cap*1.15,np.sqrt(point[8]*192/(pi*max(7,speed))))
            if prev is not None and point[9]-prev[2]<.012 and np.linalg.norm(p-prev[0])<3.95*(radius+prev[1]):
                q,sr,_=prev
                for u in np.linspace(0.,1.,int(1+np.linalg.norm(p-q)/.036)+1)[1:]:
                    cloud.append((*(q*(1-u)+p*u),sr+(radius-sr)*u))
            else:cloud.append((*p,cap))
            prev=(p,radius,point[9])
    arr=np.array(cloud,'f')
    v=np.empty((500000,3),'f')
    faces=np.empty((500000,4),'i')
    n=np.zeros(2,'i')
    library.liquid(arr.ctypes.data,len(arr),v.ctypes.data,faces.ctypes.data,n.ctypes.data)
    if n[0]<3:return
    o=mesh('Liquid',v[:n[0]],faces[:n[1]],stream)
    smooth=o.modifiers.new('surface relaxation','SMOOTH')
    smooth.iterations=3
    smooth.factor=.49
    return o
bubblemat=material('Air',(.95,.995,1.),.016,0,.935,1./1.333)
new,link,b=graph(bubblemat)
glassbubble=new('ShaderNodeBsdfGlass')
glassbubble.inputs['IOR'].default_value=.7502
glassbubble.inputs['Roughness'].default_value=.009
link(glassbubble.outputs[0],bubblemat.node_tree.nodes['Material Output'].inputs[0])
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1.)
o=bpy.context.object
bp=np.array([v.co[:] for v in o.data.vertices])
bf=np.array([list(f.vertices) for f in o.data.polygons])
bpy.data.objects.remove(o,do_unlink=True)
def foamair(f):
    b=bubbles[bubbles[:,0]==f]
    if len(b)==0:return
    coords=b[:,None,1:4]+bp[None]*b[:,None,4:5]*1.28
    faces=bf[None]+np.arange(len(b))[:,None,None]*len(bp)
    return mesh('Bubble',coords.reshape(-1,3),faces.reshape(-1,3),bubblemat,True,False)
def ease(a,b,t):
    u=min(1.,max(0.,(t-a)/(b-a)))
    return u*u*(3.-2*u)
def shot(f):
    t=f/24
    if roller:
        a=ease(0,3.32,t)
        b=ease(4.2,8.,t)
        target=Vector((-5.65+4.33*a+6.77*b,-1.51,6.19-.29*a+.49*b))
        theta=-.316-.067*a+.621*b
        elevation=.364-.179*a+.173*b
        width=24.15-6.26*a+6.63*b
    else:
        a=ease(.15,2.67,t)
        b=ease(3.31,5.24,t)
        c=ease(5.15,7.81,t)
        target=Vector((0,-.76-1.63*a+1.37*b,5.65-3.16*a+.59*b+1.55*c))
        theta=.445-.332*a-.233*b-.228*c
        elevation=.369-.283*a+.018*b+.172*c
        width=22.12-5.84*a+.65*b+3.04*c
    direction=Vector((cos(elevation)*sin(theta),-cos(elevation)*cos(theta),sin(elevation)))
    cam.location=target+direction*(width*cam.data.lens/36.)
    cam.data.dof.focus_distance=(target-cam.location).length-1.34
    cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
def update(f):
    shot(f)
    t,cx,top,level=pose[f]
    if roller:
        for wheel,sign in rolls:wheel.rotation_euler.y=-sign*(cx-pose[0,1])/2.35
    else:head.location.z=top
    a=sum(pad[f][key]*w[:,None] for key,w in coeff)
    q=sum(wet[f][key]*w for key,w in coeff)
    u=mat[:,2]/4+.5
    z=(a[:,3]-a[:,2])
    flare=(1.-z/4)*np.sin(pi*u)*.103
    v=np.c_[a[:,0] if roller else a[:,0]*(1.+flare),a[:,1]*(1.+flare),a[:,2]+z*u]
    m=q if roller else np.clip(.54+3.86*(q-u*z/4.),0.,1.)*np.minimum(1.,q*16.)
    padobj.data.vertices.foreach_set('co',v.astype('f').ravel())
    padobj.data.attributes['moisture'].data.foreach_set('value',m.astype('f'))
    padobj.data.update()
    surface(f)
    return [drops(f),foamair(f)]
for f in (range(*map(int,sequence.split(':'))) if ':' in sequence else map(int,sequence.split(','))):
    path=out/('%04d.png'%f)
    if path.exists():continue
    dynamic=update(f)
    s.render.filepath=str(path.absolute())
    bpy.ops.render.render(write_still=True)
    print('DONE',f,flush=True)
    for obj in dynamic:
        if obj:
            me=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.meshes.remove(me)

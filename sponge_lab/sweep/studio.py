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
s.cycles.max_bounces=9
s.cycles.transmission_bounces=8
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
s.view_settings.exposure=-.38
s.view_settings.look='AgX - Medium High Contrast'
s.render.fps=24
sim,folder,res,samples,sequence=sys.argv[sys.argv.index('--')+1:]
out=Path(folder)
out.mkdir(parents=True,exist_ok=True)
s.cycles.samples=int(samples)
s.render.resolution_x=s.render.resolution_y=int(res)
s.render.resolution_percentage=100
dat=np.load(Path(sim)/'motion.npz')
pad,film,levels,jets,xx,yy=[dat[k] for k in ('pad','film','ledger','flux','x','y')]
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
def spin(name,profile,cx,m,shadow=False,spout=False):
    angle=np.linspace(0,2*pi,192,endpoint=False)[None,:]
    r,z=np.array(profile).T[:,:,None]
    if spout:
        d=np.exp(-(np.sin((angle-3.45)*.5)/.14)**2)
        fac=np.clip(1-(6.8-z)/1.,0,1)**2
        r=r+.57*fac*d
        z=z+.09*fac*d
    coords=np.stack(np.broadcast_arrays(cx+r*np.cos(angle),r*np.sin(angle),z),axis=-1)
    return mesh(name,coords.reshape(-1,3),grid(len(profile),192,True)[:,::-1],m,True,shadow)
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
area((-24,-12,31),13400,25,19,(1,.933,.87))
area((-18,21,23),30500,14,22,(.89,.94,1.))
area((29,-6,17),3700,8,22,(1,.97,.93))
area((27,12,33),9300,9,23,(.97,.99,1.))
bpy.ops.object.camera_add()
cam=s.camera=bpy.context.object
cam.data.lens=56.
cam.data.clip_end=630
cam.data.dof.use_dof=True
cam.data.dof.aperture_fstop=.46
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
geometry=new('ShaderNodeNewGeometry')
dist=new('ShaderNodeVectorMath')
dist.operation='DISTANCE'
link(geometry.outputs['Position'],dist.inputs[0])
dist.inputs[1].default_value=(14,0,0)
scale=new('ShaderNodeMath')
scale.operation='MULTIPLY'
scale.inputs[1].default_value=.2
link(dist.outputs[1],scale.inputs[0])
occlusion=ramp(new,link,scale.outputs[0],[(.37,(.88,.94,.975)),(.49,(.112,.119,.131)),(.54,(.288,.294,.29)),(.71,(1.,1.,1.))])
baseTint=new('ShaderNodeMixRGB')
baseTint.blend_type='MULTIPLY'
baseTint.inputs[0].default_value=.9
link(color,baseTint.inputs[1])
link(occlusion,baseTint.inputs[2])
fiber=noise(new,link,tex.outputs['Object'],11.,3.)
micro=new('ShaderNodeMixRGB')
micro.blend_type='MULTIPLY'
micro.inputs[0].default_value=.225
link(baseTint.outputs[0],micro.inputs[1])
link(fiber,micro.inputs[2])
link(micro.outputs[0],b.inputs[0])
link(bump(new,link,grain,.025,.47,bump(new,link,fiber,.012,.33)),b.inputs['Normal'])
box((0,0,-1.05),(750,750,2.1),wood,.8)
# Refractive, rolled beaker lip, a drawn pour spout and fired enamel scale.
glass=material('Borosilicate',(.94,.98,1),.027,0,1,1.46)
fluid=material('Water',(.974,.995,1.),.014,0,1.,1.333)
stream=material('Running water',(.974,.995,1.),.014,0,1.,1.333)
for liquid in (stream,fluid):
    new,link,b=graph(liquid)
    tint=new('ShaderNodeVolumeAbsorption')
    tint.inputs['Color'].default_value=(.163,.81,.97,1.)
    tint.inputs['Density'].default_value=.135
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
    for mode in ['camera','diffuse','shadow','volume_scatter']:
        setattr(o,'visible_'+mode,False)
    m.cycles.emission_sampling='NONE'
card('strip left',(-19,17,21),(-6,0,0),(2.6,39),11.)
card('Flag left',(-8,17,11),(-4,0,0),(10,36),.031)
card('rim',(2,21,12),(-2,0,0),(2.1,36),14.)
card('black',(-4,15,5),(14,0,5),(9,25),.12)
card('right',(27,10,10),(14,0,5),(4.8,32),10.)
card('right flag',(22,17,11),(14,0,5),(8,32),.16)
card('top light',(18,18,19),(14,0,9),(2.3,29),12.)
profile=[(.001,.056),(2.28,.056),(2.39,.01),(2.48,.017),(2.54,.06),(2.574,.15),(2.58,.27),(2.57,6.26),(2.59,6.41),(2.69,6.55),(2.73,6.61),(2.73,6.69),(2.7,6.735),(2.64,6.75),(2.575,6.71),(2.51,6.63),(2.47,6.42),(2.47,.54),(2.43,.425),(2.27,.36),(.001,.36)]
spin('100 mL',profile,14.,glass,False,True)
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
bpy.data.objects['100 mL'].visible_shadow=True
surface=fluid.copy()
surface.name='Meniscus'
for node in surface.node_tree.nodes:
    if node.type=='BSDF_TRANSPARENT':
        node.inputs[0].default_value=(.412,.418,.424,1)
    if node.type=='VOLUME_ABSORPTION':
        node.inputs['Density'].default_value=.0
    if node.type=='BSDF_PRINCIPLED':
        node.inputs['Base Color'].default_value=(1.,1.,1.,1.)
        node.inputs['Roughness'].default_value=.009
def label(text,az,z,size):
    bpy.ops.object.text_add(location=(14+2.587*sin(az),-2.587*cos(az),z),rotation=(pi/2,0,az))
    o=bpy.context.object
    o.data.body=text
    o.data.size=size
    o.data.align_x='CENTER'
    o.data.align_y='CENTER'
    o.data.extrude=.003
    o.data.materials.append(enameled)
for v in range(10,111,5):
    z=.36+v/(pi*2.47**2)
    long=v%20==0
    theta=.64
    l=.89 if long else (.56 if v%10==0 else .31)
    u=theta+l/5.17
    o=box((14+2.577*sin(u),-2.577*cos(u),z),(l,.024,.038 if long else .025),enameled,0)
    o.rotation_euler.z=u
    if long: label(str(v),theta-.173,z,.377)
label("mL",.464,6.075,.271)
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
loc=new('ShaderNodeSeparateXYZ')
link(p,loc.inputs[0])
sat=new('ShaderNodeMath')
sat.operation='SUBTRACT'
link(loc.outputs['Z'],sat.inputs[1])
add=new('ShaderNodeMath')
add.operation='ADD'
link(sat.outputs[0],add.inputs[0])
link(noise(new,link,p,1.24,2),add.inputs[1])
wet=ramp(new,link,add.outputs[0],[(.23,(.94,.642,.086)),(.63,(.689,.313,.038))])
def mult(a,b,amount):
    h=new('ShaderNodeMixRGB')
    h.blend_type='MULTIPLY'
    h.inputs[0].default_value=amount
    link(a,h.inputs[1]);link(b,h.inputs[2])
    return h.outputs[0]
link(mult(mult(mult(wet,pore,.967),fine,.77),no,.35),b.inputs[0])
link(ramp(new,link,add.outputs[0],[(.26,(.78,)*3),(.56,(.275,)*3)]),b.inputs['Roughness'])
link(ramp(new,link,add.outputs[0],[(.18,(0.,)*3),(.85,(.39,)*3)]),b.inputs['Coat Weight'])
b.inputs['Coat Roughness'].default_value=.18
link(u,b.inputs['Coat Normal'])
scrub=material('Scour',(.004,.11,.067),.8)
new,link,b=graph(scrub)
attr=new('ShaderNodeAttribute')
attr.attribute_name='rest'
n=noise(new,link,attr.outputs['Vector'],13,3)
link(ramp(new,link,n,[(.27,(.002,.016,.012)),(.6,(.01,.194,.121)),(.85,(.048,.28,.19))]),b.inputs[0])
link(bump(new,link,n,.29,.97),b.inputs['Normal'])
def objpad(low,high,r,m):
    verts=[]
    fs=[]
    for axis in range(3):
        for sign in (-1,1):
            dim=np.array([10.,8.,high-low])
            n1,n2=(axis+1)%3,(axis+2)%3
            a,b=int(dim[n1]*13)+1,int(dim[n2]*13)+1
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
    pos=(v+[5,4,2])*2.
    lo=np.minimum(pos.astype(int),[19,15,7])
    w=pos-lo
    picks=[]
    for di in np.ndindex((2,2,2)):
        picks.append((tuple((lo+di).T),np.where(di,w,1-w).prod(axis=1)[:,None]))
    return obj,picks
pads=[objpad(-2.,1.57,.335,foam),objpad(1.54,2.,.136,scrub)]
# Parallel grip driven from the two end-face boundary conditions.
jaws=[]
for sign in (-1,1):
    arm=bpy.data.objects.new('wrist',None)
    s.collection.objects.link(arm)
    jaws.append(arm)
    def plate(x,y,z,w,d,h,m,r):
        o=box((sign*x,y,z),(w,d,h),m,r)
        o.parent=arm
        return o
    plate(.104,0,.15,.24,6.62,2.18,rubber,.109)
    plate(.41,0,.15,.52,6.61,2.19,white,.16)
    plate(.515,0,1.85,.499,1.49,4.02,metal,.145)
    plate(.515,0,4.81,.75,1.8,2.49,white,.145)
    plate(.525,0,14.,.55,1.,17.,silver,.13)
    plate(.515,-.89,4.42,.57,.045,.135,metal,.02)
    for j in (-1,1):
        bpy.ops.mesh.primitive_cylinder_add(vertices=40,radius=.168,depth=.135,location=(sign*.681,j*2.44,.15),rotation=(0,pi/2,0))
        o=bpy.context.object
        o.parent=arm
        o.data.materials.append(silver)
def waterfilm(f):
    z=film[f]
    active=(z[:-1,:-1]+z[1:,:-1]+z[:-1,1:]+z[1:,1:])>.008
    if not active.any():return
    face=grid(*z.shape)[active.ravel()]
    return mesh('Spill',np.stack([xx,yy,z-.003],axis=-1).reshape(-1,3),face,surface,True,True)
import ctypes as ct
library=ct.CDLL(str((out/'liquid.so').absolute()))
library.liquid.argtypes=[ct.c_void_p,ct.c_int,ct.c_float,ct.c_float,ct.c_float,ct.c_void_p,ct.c_void_p,ct.c_void_p]
library.liquid.restype=None
def beaker(f):
    h=levels[f,4]/(pi*2.47**2)
    power=sum((levels[j,4]-levels[j-1,4])*np.exp(-.27*(f-j)) for j in range(max(1,f-20),f+1))
    rows=jets[jets[:,0]==f]
    if h<.002 and not len(rows):return
    cloud=[]
    for side in range(5):
        points=rows[rows[:,1]==side]
        if not len(points):continue
        prev=None
        for point in points:
            p=point[2:5].copy()
            p[0]-=14.
            speed=abs(point[7])
            vol=point[8]
            if vol<.00015:
                prev=None
                continue
            radius=np.sqrt(vol*192/(pi*max(7,speed)))
            cap=(vol*.75/pi)**(1/3)
            p[0]+=.037*sin(65.*point[9]+side)
            p[1]+=.035*cos(79.*point[9]+side)
            if prev is None or side>=3 or point[9]-prev[2]>.0053:
                if side>=3:radius=cap
                cloud.append((*p,max(radius,cap*.68)))
            else:
                q,sr,_=prev
                line=np.linalg.norm(p-q)
                if line < 3.9*(radius+sr):
                    for u in np.linspace(0.,1.,int(1+line/.033)+1)[1:]:
                        r=(sr+(radius-sr)*u)*(1.+.018*np.sin(5.2*(q[2]*(1-u)+p[2]*u)-1.16*f))
                        cloud.append((*(q*(1-u)+p*u),r))
                else:cloud.append((*p,cap))
            prev=(p,radius,point[9])
    arr=np.array(cloud,'f')
    v=np.empty((500000,3),'f')
    faces=np.empty((500000,4),'i')
    n=np.zeros(2,'i')
    library.liquid(arr.ctypes.data,len(arr),h,min(1.78,power*.64),f,v.ctypes.data,faces.ctypes.data,n.ctypes.data)
    if n[0]<3:return
    obj=mesh('Liquid',v[:n[0]],faces[:n[1]],fluid,True,True)
    smooth=obj.modifiers.new('surface relaxation','SMOOTH')
    smooth.iterations=4
    smooth.factor=.52
    return obj
def ease(a,b,t):
    u=min(1.,max(0.,(t-a)/(b-a)))
    return u*u*(3.-2*u)
def shot(f):
    t=f/24
    a=ease(.27,3.76,t)
    intro=ease(.04,1.16,t)-ease(1.63,3.34,t)
    b=ease(3.41,5.27,t)
    c=ease(5.,9.,t)
    detail=ease(5.08,6.27,t)-ease(7.65,8.97,t)
    target=Vector((-7.81+11.71*a+10.1*b-1.15*intro,-1.*intro,1.49+.32*a-.84*intro+6.68*b-.3*c-1.99*detail))
    theta=.25-.37*a+.008*b+.535*c+.327*intro
    elevation=.756-.108*a-.203*b-.031*c-.05*detail-.187*intro
    direction=Vector((cos(elevation)*sin(theta),-cos(elevation)*cos(theta),sin(elevation)))
    width=33.-9.4*a+.3*b-.31*c-8.38*detail-13.77*intro
    cam.location=target+direction*(width*cam.data.lens/36.)
    cam.data.dof.focus_distance=(target-cam.location).length-1.4
    cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
def update(f):
    shot(f)
    nodes=pad[f]
    sat.inputs[0].default_value=-2.58+3.96*(levels[f,2]/39)**.58
    for obj,interps in pads:
        p=sum(nodes[key]*weight for key,weight in interps)
        obj.data.vertices.foreach_set('co',p.astype('f').ravel())
        obj.data.update()
    for j,o in enumerate(jaws):
        o.location=nodes[j*20,8,4]
    return [waterfilm(f),beaker(f)]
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

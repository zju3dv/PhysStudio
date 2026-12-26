import bpy as b, numpy as np, math,sys,pathlib,json,time,os
from mathutils import Vector
from math import radians,cos,sin,pi
P=pathlib.Path
sys.path.insert(0,str(P(__file__).resolve().parent))
from layout import keys
args=sys.argv[sys.argv.index('--')+1:]
run,dest,name,res,samp,numbers=args
out=P(dest)
out.mkdir(parents=True,exist_ok=True)
record=np.load(P(run)/(name+'.npz'))
X,G,A,Rad=[record[k] for k in ('x','geom','pose','radius')]
brush=name=='brush'
b.ops.wm.read_factory_settings(use_empty=True)
S=b.context.scene
S.render.engine='CYCLES'
if os.environ.get('PHYSSTUDIO_DEVICE') == 'cpu':
    S.cycles.device='CPU'
    S.cycles.denoiser='OPENIMAGEDENOISE'
else:
    pref=b.context.preferences.addons['cycles'].preferences
    pref.compute_device_type='OPTIX'
    pref.refresh_devices()
    for dev in pref.devices:
        dev.use=dev.type=='OPTIX'
    if not any(dev.use for dev in pref.devices):
        raise RuntimeError('No OptiX device available')
    S.cycles.device='GPU'
    S.cycles.denoiser='OPTIX'
S.cycles.samples=int(samp)
S.cycles.use_denoising=True
S.cycles.max_bounces=3
S.cycles.diffuse_bounces=1
S.cycles.glossy_bounces=2
S.cycles.sample_clamp_indirect=2.0
S.cycles.use_adaptive_sampling=False
S.render.use_persistent_data=True
S.render.resolution_x=S.render.resolution_y=int(res)
S.render.resolution_percentage=100
S.render.image_settings.file_format='JPEG'
S.render.image_settings.quality=99
S.view_settings.look='AgX - Medium High Contrast'
S.world=b.data.worlds.new('studio')
S.world.color=(.092,.11,.15)
rng=np.random.default_rng(226)
def mat(n,color,rough=.4,metal=0,texture=0,glow=0):
    m=b.data.materials.new(n)
    m.use_nodes=True
    tree=m.node_tree
    bs=tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Metallic'].default_value=metal
    if n in ['Basalt blue','Blue grey','Persimmon']:
        bs.inputs['Specular IOR Level'].default_value=.245
    if glow:
        bs.inputs['Emission Color'].default_value=(*color,1)
        bs.inputs['Emission Strength'].default_value=glow
    if texture:
        t=tree.nodes.new('ShaderNodeTexCoord')
        noise=tree.nodes.new('ShaderNodeTexNoise')
        tree.links.new(t.outputs['Object'],noise.inputs['Vector'])
        noise.inputs['Scale'].default_value=texture
        noise.inputs['Detail'].default_value=2
        bump=tree.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.23
        bump.inputs['Distance'].default_value=.06
        tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    return m
def grain(ma,scale,c1,c2):
    tree=ma.node_tree
    bs=tree.nodes.get('Principled BSDF')
    t=tree.nodes.new('ShaderNodeTexCoord')
    n=tree.nodes.new('ShaderNodeTexNoise')
    mul=tree.nodes.new('ShaderNodeVectorMath')
    mul.operation='MULTIPLY'
    mul.inputs[1].default_value=scale
    tree.links.new(t.outputs['Object'],mul.inputs[0])
    tree.links.new(mul.outputs[0],n.inputs['Vector'])
    n.inputs['Scale'].default_value=1
    n.inputs['Detail'].default_value=5
    n.inputs['Distortion'].default_value=.18
    ramp=tree.nodes.new('ShaderNodeValToRGB')
    e=ramp.color_ramp.elements
    e[0].position=.25
    e[1].position=.78
    e[0].color=(*c1,1.)
    e[1].color=(*c2,1.)
    tree.links.new(n.outputs['Fac'],ramp.inputs['Fac'])
    tree.links.new(ramp.outputs[0],bs.inputs['Base Color'])
def obj(n,mesh):
    ob=b.data.objects.new(n,mesh)
    S.collection.objects.link(ob)
    return ob
def mesh(n,v,f,m,smooth=True,idx=None):
    g=b.data.meshes.new(n)
    g.from_pydata(np.array(v).reshape((-1,3)).tolist(),[],f)
    ob=obj(n,g)
    for ma in (m if type(m)==list else [m]):
        g.materials.append(ma)
    if smooth:
        g.polygons.foreach_set('use_smooth',np.ones(len(g.polygons),bool))
    if idx is not None:
        g.polygons.foreach_set('material_index',np.ascontiguousarray(idx,dtype=np.int32))
    g.update()
    return ob
def update(ob,v):
    ob.data.vertices.foreach_set('co',np.ascontiguousarray(v.reshape(-1),dtype=np.float32))
    ob.data.update()
def sides(n,r,lid=True):
    f=[(i*r+j,i*r+(j+1)%r,(i+1)*r+(j+1)%r,(i+1)*r+j) for i in range(n-1) for j in range(r)]
    if lid:f+=[tuple(range(r-1,-1,-1)),tuple(range(r*(n-1),n*r))]
    return f
def rounded(w,h,r,z):
    coords=[]
    for i in range(4):
        for a in np.linspace(i*pi/2,(i+1)*pi/2,7):
            coords.append(((1 if i in (0,3) else -1)*(w/2-r)+r*cos(a),(1 if i<2 else -1)*(h/2-r)+r*sin(a),z))
    return coords
def rect(n,xy,rows,ma):
    v=[rounded(w,h,r,z) for w,h,r,z in rows]
    m=mesh(n,v,sides(len(v),28),ma)
    m.location=(*xy,0)
    return m
def box(n,x,y,z,w,h,d,r,ma):
    s=min(d*.24,.7)
    return rect(n,(x,y),[(w-2*s,h-2*s,r-s*.7,z),(w-.5*s,h-.5*s,r,z+.27*s),(w,h,r,z+s),(w,h,r,z+d-s),(w-.5*s,h-.5*s,r,z+d-.27*s),(w-2*s,h-2*s,r-s*.7,z+d)],ma)
navy=mat('Basalt blue',(.023,.028,.035),.48,0,5.)
slate=mat('Blue grey',(.063,.073,.086),.45,0,4.)
light=mat('Legend',(.67,.65,.6),.39)
amber=mat('Persimmon',(.42,.084,.032),.4,0,4)
graphite=mat('Anodized',(.085,.115,.142),.33,.74,6.)
black=mat('Black oxide',(.009,.013,.018),.45,.27)
alloy=mat('Machined',(.54,.60,.64),.26,.93)
bronze=mat('Champagne',(.5,.45,.37),.31,.91,3.)
rubber=mat('Silicone',(.011,.012,.014),.62,0,8.)
table=mat('Matte linen',(.245,.279,.318),.65,0,4.)
grain(table,(.014,.55,.25),(.031,.015,.009),(.17,.088,.051))
box('Desktop',0,0,-31,2000,2000,10,8,table)
grain(rubber,(3.,3.,3.),(.008,.009,.011),(.025,.027,.029))
grain(navy,(.5,.5,.7),(.02,.023,.03),(.028,.032,.039))
def cord(name,pts,r,ma):
    curve=b.data.curves.new(name,'CURVE')
    curve.dimensions='3D'
    curve.resolution_u=16
    curve.bevel_depth=r
    curve.bevel_resolution=4
    curve.materials.append(ma)
    path=curve.splines.new('BEZIER')
    path.bezier_points.add(len(pts)-1)
    for pt,co in zip(path.bezier_points,pts):
        pt.co=co
        pt.handle_left_type=pt.handle_right_type='AUTO'
    obj(name,curve)
cord('Braided USB cable',[(-95,61,-15),(-95,84,-15),(-79,106,-17),(-11,111,-18.5),(47,123,-18.5),(69,163,-18.5),(69,725,-18.5)],2.4,rubber)
box('USB sleeve',-95,71,-17.9,12,18,6,1.2,black)
box('USB relief',-95,80,-17.4,7,7,5,1,rubber)

box('Chassis',-72.5,0,-20.7,298,126,10.2,6,graphite)
box('Seam',-72.5,0,-15.8,298.4,126.4,1.3,6,black)
box('Deck',-72.5,0,-10.5,297.8,125.8,1.6,6,graphite)
box('Backplate',-72.5,0,-9.1,286,115,.5,3,black)
def text(n,x,y,size,ma):
    c=b.data.curves.new(n,'FONT')
    c.body=n
    c.align_x='CENTER'
    c.align_y='CENTER'
    c.size=size
    c.offset=.032
    c.resolution_u=4
    c.materials.append(ma)
    ob=obj(n,c)
    ob.location=(x,y,.025)
for x,y,w,n in keys():
    if x< -174:continue
    ma=amber if n=='enter' else (slate if len(n)>1 or n in '<v>^' else navy)
    rect('Key '+n,(x,y),[(w+1.9,17.4,2,-8.56),(w+2.35,17.85,2,-8.25),(w+2.3,17.8,2,-7.7),(w+.18,15.68,1.85,-1.),(w-.13,15.37,1.73,-.5),(w-.8,14.7,1.54,-.13),(w-1.65,13.85,1.28,0.),(w-2.25,13.25,1.1,0.)],ma)
    if n:
        text(n,x,y,5.6 if len(n)==1 else 3.95,light)
grit=[mat('Dust',c,.9,0,0,.025) for c in [(.235,.184,.132),(.31,.27,.203),(.55,.504,.415),(.38,.36,.31),(.135,.126,.12)]]
# Vary grain aspect ratios. A small subset represents thin lint.
V=np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
N=len(Rad)
V=(V[None,:,:]+rng.normal(0,.1,(N,6,3)))*Rad[:,None,None]
V[:,:,0]*=rng.uniform(1.,2.,(N,1))
V*=.83
V[:1650,:,0]*=3.45
V[:1650,:,1:]*=.56
ang=rng.uniform(0,pi,(N,1))
V[:,:,0],V[:,:,1]=V[:,:,0]*np.cos(ang)-V[:,:,1]*np.sin(ang),V[:,:,0]*np.sin(ang)+V[:,:,1]*np.cos(ang)
faces=np.array([(i,(i+1)%4,4) for i in range(4)]+[((i+1)%4,i,5) for i in range(4)])
dust=mesh('Lint and dust',V,(faces[None,:,:]+6*np.arange(N)[:,None,None]).reshape(-1,3).tolist(),grit,True,np.repeat(rng.integers(0,5,N),8))
def lathe(rz,segments=96):
    t=np.arange(segments)[None,:]*2*pi/segments
    r,z=np.array(rz).T
    return np.stack([r[:,None]*np.cos(t),r[:,None]*np.sin(t),np.broadcast_to(z[:,None],(len(z),segments))],axis=2)
def spun(n,rz,ma):
    ob=mesh(n,lathe(rz),sides(len(rz),96),ma)
    ob.parent=tool
    return ob
def tubes(n,coords,radius,ma,idx=None):
    B,K,_=coords.shape
    faces=np.array(sides(K,5,False))[None,:,:]+5*K*np.arange(B)[:,None,None]
    ob=mesh(n,tubeverts(coords,radius),faces.reshape(-1,4).tolist(),ma,True,None if idx is None else np.repeat(idx,(K-1)*5))
    return ob
def tubeverts(coords,radius):
    d=np.gradient(coords,axis=1)
    def norm(v):return v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-8)
    a=norm(np.cross(d,np.array([0,1.,0])))
    c=norm(np.cross(d,a))
    t=np.arange(5)[None,None,:,None]*(2*pi/5)
    return coords[:,:,None,:]+radius[:,:,None,None]*(np.cos(t)*a[:,:,None,:]+np.sin(t)*c[:,:,None,:])
# Short, loose, curved fibers attached to tracked particles.
nLint=645
u=np.linspace(-1,1,10)[None,:]
angle=rng.uniform(0.,np.pi*2,(nLint,1))
extent=rng.lognormal(.135,.5,(nLint,1))
phase=rng.uniform(0.,np.pi*2,(nLint,1))
cross=extent*np.sin(phase+u*3.6)*.18
xx=u*extent*np.cos(angle)+cross*np.sin(angle)
yy=u*extent*np.sin(angle)-cross*np.cos(angle)
curl=np.stack([xx,yy,np.abs(np.sin(phase+u*3.6))*.12],axis=-1)
rLint=rng.uniform(.024,.055,(nLint,1))*(1-.6*u*u)
lint=tubes('Swept filaments',X[0,:nLint,None,:]+curl,rLint,grit,rng.integers(0,5,nLint))
tool=obj('Grip',None)
if not brush:
    tool.rotation_euler[1]=radians(-49.1)
    spun('Nozzle',[(2.48,2),(2.48,0),(2.93,0),(3.15,.35),(3.33,5),(3.65,15),(4.9,28),(5.8,34),(5.9,36)],rubber)
    spun('Coupling',[(5.8,33),(6.2,33.4),(6.8,37),(7.5,38),(7.8,40),(7.,42)],black)
    spun('Lock',[(6.62,36.1),(6.75,36.3),(6.87,36.9),(6.68,37)],graphite)
    spun('Inlet',[(5.,98),(5.4,100),(5.5,101.5),(4.9,102),(4.6,103),(3.8,103.4),(3.1,103.4),(3.,102)],black)
    spun('Inlet seat',[(4.8,101),(5.6,101),(5.6,101.6),(5.3,101.8)],alloy)
    def bulb(s):
        v=np.linspace(0,1,79)[:,None]
        theta=np.arange(192)[None,:]*(2*pi/192)
        z=39+61*v+theta*0
        r=6.2*(1-v)+5.1*v+np.sin(pi*v)**.61*(14.98+10.7*(v-.5))
        r=r*(1+.047*np.sin(pi*v)*(1.-2.1*(.5+.5*np.cos(14*theta))**3))
        sq=np.sin(pi*v)**1.45
        return np.stack([r*np.cos(theta)*(1-.53*s*sq),r*np.sin(theta)*(1+.08*s*sq),z],axis=2)
    body=mesh('Fluted bellows',bulb(0),sides(79,192),rubber)
    body.parent=tool
else:
    tool.rotation_euler[1]=radians(15.)
    wood=mat('Cherrywood',(.30,.075,.026),.33,0,2.)
    grain(wood,(.68,.57,.029),(.088,.024,.009),(.309,.103,.03))
    def ferrule(n,rows,ma):
        ob=rect(n,(0,0),rows,ma)
        ob.parent=tool
    ferrule('Collar',[(9.2,36,3.,-1.6),(9.4,36.3,3.,-1.45),(9.4,36.3,3.,.4),(9,36,3,.63),(9,36,3,15.),(10.5,35,3.3,20),(10.7,34.8,3.4,22)],bronze)
    for z in [14,16,20]:
        ferrule('Crimp',[(9.8,36.25,3,z),(10.65,36.55,3,z+.23),(10.65,36.55,3,z+.7),(9.8,36.25,3,z+1.03)],bronze)
    ferrule('Handle',[(10.4,34.2,4,21),(11.,34.8,4,22.1),(11.2,34.8,4,23),(11.7,34.8,4,30),(12,32,4,33),(13,25,5,37),(14.3,17,7,42),(14.4,15,7,49),(15,15,7.45,82),(13,13,6.45,114),(10,10,4.9,120),(5,5,2.4,122)],wood)
    hairm=[mat('Goat hair',c,.58) for c in [(.32,.20,.11),(.255,.148,.066),(.095,.049,.022),(.6,.44,.28),(.47,.315,.15)]]
    L=G.reshape(len(X),-1,13,3)
    widths=rng.uniform(.181,.247,(L.shape[1],1))*np.linspace(1,.55,13)[None,:]
    hair=tubes('Bristles',L[0],widths,hairm,rng.integers(0,5,len(widths)))
def aim(ob,pos,look):
    ob.location=pos
    ob.rotation_euler=(Vector(look)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
def area(pos,color,power,w,h):
    l=b.data.lights.new('Softbox','AREA')
    l.shape='RECTANGLE'
    l.size=w
    l.size_y=h
    l.energy=power
    l.color=color
    o=obj('Area',l)
    aim(o,pos,(0,0,0))
area((-170,135,125),(1.,.844,.694),1600000,162,95)
area((100,-115,205),(.795,.883,1.),465000,225,180)
area((120,145,63),(.795,.89,1.),170000,45,140)
cam=obj('Macro lens',b.data.cameras.new('Camera'))
S.camera=cam
cam.data.lens=69.
cam.data.clip_end=2500
cam.data.dof.use_dof=True
cam.data.dof.aperture_fstop=.014
for i in (range(len(X)) if numbers=='all' else map(int,numbers.split(','))):
    start=time.time()
    f=i/(len(X)-1)
    x,y,z,s,flow=A[i]
    tool.location=(x,y,z)
    update(dust,X[i,:,None,:]+V)
    update(lint,tubeverts(X[i,:nLint,None,:]+curl,rLint))
    if brush:
        update(hair,tubeverts(L[i],widths))
        target=(9+.21*x,.55*y,14.)
        yaw=radians(38-22*f)
        elevation=radians(31+10*f)
        distance=326-47*sin(f*pi)
    else:
        update(body,bulb(s))
        target=(-26-3*f,.46*y,17.)
        yaw=radians(-3+16*f)
        elevation=radians(34+8*f)
        distance=470-32*sin(f*pi)
    if brush and 55<=i<=101:
        target=(.52*x-2,y,7)
        yaw=radians(32.-(i-55)*.215)
        elevation=radians(23.+.09*(i-55))
        distance=209
    elif not brush and 42<=i<=111:
        target=(3.,.67*y-3,9)
        yaw=radians(21-(i-42)*.26)
        elevation=radians(26.-.069*(i-42))
        distance=237-43*sin((i-42)*pi/69)
    cam.data.dof.aperture_fstop=.017 if brush and 55<=i<=101 else .012
    pos=np.array(target)+distance*np.array([sin(yaw)*cos(elevation),-cos(yaw)*cos(elevation),sin(elevation)])
    aim(cam,pos,target)
    cam.data.dof.focus_distance=distance+(-4 if brush and 55<=i<=101 else 4)
    fn=out/(name+'_%03d.jpg'%i)
    S.render.filepath=str(fn.resolve())
    b.ops.render.render(write_still=True)
    print('FRAME',i,time.time()-start,flush=True)

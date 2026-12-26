"""Macro photography of the saved Warp states. Coordinates are millimetres."""
import os, sys, time
from pathlib import Path
from math import pi, sin, cos, radians
import numpy as np
import bpy as b
from mathutils import Vector
sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import (CX, HUB, R, BLADES, PITCH, blade, blade_z, FINS, XFIN, WIDTH,
                    HALF_X, HALF_Q, CORNER, AXIS, TANGENT, smooth, FRAMES)

case, dest, start, stop, size, samples = sys.argv[sys.argv.index('--')+1:]
assert case=='vacuum'
root = Path(dest)
out = root.parent/'frames'
out.mkdir(parents=True,exist_ok=True)
record = np.load(root/'states.npz')
X, status, props, lint, motion = (record[k] for k in ('x','status','props','lint','motion'))
assert len(X)==FRAMES
b.ops.wm.read_factory_settings(use_empty=True)
SC=b.context.scene
SC.render.engine='CYCLES'
if os.environ.get('PHYSSTUDIO_DEVICE','GPU').upper()=='CPU':
    SC.cycles.device='CPU'
    SC.cycles.denoiser='OPENIMAGEDENOISE'
else:
    pref=b.context.preferences.addons['cycles'].preferences
    pref.compute_device_type='OPTIX'
    pref.refresh_devices()
    for dev in pref.devices:
        dev.use=dev.type=='OPTIX'
        print(dev.name,dev.type,dev.use)
    if not any(dev.use for dev in pref.devices):
        raise RuntimeError('No OptiX device available')
    SC.cycles.device='GPU'
    SC.cycles.denoiser='OPTIX'
SC.cycles.samples=int(samples)
SC.cycles.use_denoising=True
SC.cycles.max_bounces=4
SC.cycles.diffuse_bounces=2
SC.cycles.glossy_bounces=3
SC.cycles.sample_clamp_indirect=2.
SC.cycles.use_adaptive_sampling=False
SC.render.use_persistent_data=True
SC.render.resolution_x=SC.render.resolution_y=int(size)
SC.render.resolution_percentage=100
SC.render.image_settings.file_format='PNG'
SC.render.image_settings.color_mode='RGB'
SC.render.image_settings.compression=8
SC.render.fps=24
SC.view_settings.look='AgX - Medium High Contrast'
SC.world=b.data.worlds.new('Overhead bounce')
SC.world.color=(.135,.16,.21)
rng=np.random.default_rng(8834)

def mat(name,color,rough=.38,metal=0,texture=0,amount=.14):
    m=b.data.materials.new(name)
    m.use_nodes=True
    t=m.node_tree
    bs=t.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Metallic'].default_value=metal
    if texture:
        coord=t.nodes.new('ShaderNodeTexCoord')
        n=t.nodes.new('ShaderNodeTexNoise')
        t.links.new(coord.outputs['Object'],n.inputs['Vector'])
        n.inputs['Scale'].default_value=texture
        n.inputs['Detail'].default_value=3
        bump=t.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=amount
        bump.inputs['Distance'].default_value=.034
        t.links.new(n.outputs['Fac'],bump.inputs['Height'])
        t.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
        ramp=t.nodes.new('ShaderNodeValToRGB')
        e=ramp.color_ramp.elements
        e[0].color=(*(np.array(color)*.63),1.)
        e[1].color=(*(np.array(color)*1.34),1.)
        t.links.new(n.outputs['Fac'],ramp.inputs[0])
        t.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    return m

def obj(n,data=None):
    ob=b.data.objects.new(n,data)
    SC.collection.objects.link(ob)
    return ob

def mesh(n,v,f,m,sh=True,idx=None):
    g=b.data.meshes.new(n)
    g.from_pydata(np.asarray(v).reshape(-1,3).tolist(),[],f)
    ob=obj(n,g)
    for ma in (m if isinstance(m,list) else [m]):
        g.materials.append(ma)
    if sh:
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
    if lid:
        f.extend([tuple(range(r-1,-1,-1)),tuple(range(r*(n-1),n*r))])
    return f

def rounded(w,h,r,z):
    r=min(w*.499,h*.499,max(.001,r))
    return [((1 if i in (0,3) else -1)*(w/2-r)+r*cos(a),
             (1 if i<2 else -1)*(h/2-r)+r*sin(a),z)
            for i in range(4) for a in np.linspace(i*pi/2,(i+1)*pi/2,7)]

def rect(n,x,y,rows,m,lid=True):
    ob=mesh(n,[rounded(*row) for row in rows],sides(len(rows),28,lid),m)
    ob.location=(x,y,0.)
    return ob

def box(n,x,y,z,w,h,d,r,m,s=.12):
    s=min(.29*d,.18*min(w,h),s,r*.75)
    rows=[(w-2*s,h-2*s,r-s,z),(w-.52*s,h-.52*s,r,z+.27*s),
          (w,h,r,z+s),(w,h,r,z+d-s),(w-.52*s,h-.52*s,r,z+d-.27*s),
          (w-2*s,h-2*s,r-s,z+d)]
    return rect(n,x,y,rows,m)

def spun(n,x,y,rz,m,steps=96,open_ends=False):
    t=np.arange(steps)*2*pi/steps
    r,z=np.array(rz).T[:,:,None]
    ob=mesh(n,np.stack([r*np.cos(t),r*np.sin(t),z+0*t],axis=2),
            sides(len(rz),steps,not open_ends),m)
    ob.location=(x,y,0)
    return ob

def disk(n,x,y,z,r,d,m,s=.09,steps=96):
    s=min(s,.33*d,r*.24)
    return spun(n,x,y,[(r-s,z),(r,z+s),(r,z+d-s),(r-.26*s,z+d-.26*s),
                       (r-s,z+d),(r-1.4*s,z+d)],m,steps)

def ring(n,x,y,z,r,R,d,m,s=.08):
    s=min(s,.32*d,.29*(R-r))
    return spun(n,x,y,[(r+s,z),(R-s,z),(R,z+s),(R,z+d-s),(R-.28*s,z+d-.28*s),
                  (R-s,z+d),(r+s,z+d),(r+.28*s,z+d-.28*s),(r,z+d-s),(r,z+s),(r+s,z)],
                  m,192 if R>12 else 96,True)

def cord(name,pts,r,ma,flat=1.):
    curve=b.data.curves.new(name,'CURVE')
    curve.dimensions='3D'
    curve.resolution_u=16
    curve.bevel_depth=r
    curve.bevel_resolution=5
    curve.materials.append(ma)
    path=curve.splines.new('BEZIER')
    path.bezier_points.add(len(pts)-1)
    for pt,co in zip(path.bezier_points,pts):
        pt.co=(co[0],co[1],co[2]/flat)
        pt.handle_left_type=pt.handle_right_type='AUTO'
    ob=obj(name,curve)
    ob.scale.z=flat
    return ob

rotor=mat('Carbon-filled nylon',(.026,.035,.048),.34,0,9.)
housing=mat('Hard anodized shroud',(.07,.088,.108),.34,.73,7.)
ink=mat('Black oxide',(.012,.015,.021),.42,.46,6.)
black=mat('Bonding strip',(.006,.008,.01),.64)
steel=mat('Nickel',(.38,.428,.49),.29,.91,11.,.055)
titanium=mat('Ti grey',(.188,.22,.26),.33,.85,6.)
gold=mat('Plated lands',(.745,.428,.119),.26,.86)
copper=mat('Drawn copper',(.66,.226,.091),.28,.91,5.,.07)
finmat=mat('Graphite fin',(.19,.22,.255),.31,.83,9.,.08)
pcb=mat('Petrol solder mask',(.009,.032,.037),.49,.21,8.)
trace=mat('Under mask',(.019,.055,.057),.39,.25)
chip=mat('Ceramic',(.023,.029,.03),.43,0,9.)
cream=mat('Insulator',(.55,.504,.413),.46)
ochre=mat('MLCC',(.26,.137,.068),.51)
orange=mat('Safety orange',(.81,.139,.028),.36,0,7.)
case=mat('Midnight enamel',(.034,.064,.103),.3,.28,7.)
rubber=mat('Moulded elastomer',(.015,.019,.024),.49,0,9.)
box('Laptop base',0,0,-13.,205,143,3,8,housing)
box('Motherboard',0,0,-10,186,124,2.1,4,pcb)
# Exposed board with grouped passive networks, solder pads and signal traces.
for side in [-1,1]:
    for j in range(37):
        y=side*(29.1+j*.61)
        x=-54+rng.uniform(-2,4)
        length=rng.uniform(4,32)
        box('Track',x+length/2,y,-7.902,length,.146,.026,.06,trace)
        disk('Via',x+length,y,-7.9,.183,.04,gold,.02,16)
        disk('Via drill',x+length,y,-7.86,.096,.015,black,.01,16)
for x0,y0,nx,ny in [(-52,-16,3,10),(-52,5,3,11),(-28,31,8,4),(-6,31,10,4),
                     (18,32,6,3),(-42,-45,7,4),(0,-44,11,4),(44,-22,4,20)]:
    for i in range(nx):
        for j in range(ny):
            x,y=x0+i*2.76,y0+1.54*j
            if rng.random()<.19:continue
            for a in [-.76,.76]:
                box('Solder',x+a,y,-7.9,.76,1.,.19,.115,steel)
            box('Passive',x,y,-7.77,1.79,.85,.75,.08,ochre if i%3 else chip)
            for a in [-.76,.76]:
                box('Terminal',x+a,y,-7.77,.41,.88,.78,.075,titanium)
for x,y in [(-42,30),(42,32),(27,-41),(-13,-44),(-60,-3)]:
    box('Controller',x,y,-7.78,10,10,1.27,.34,chip)
    disk('Pin one',x-3.8,y-3.8,-6.5,.37,.035,housing)
    for j in range(14):
        for a in [-5.25,5.25]:
            box('Lead',x+a,y+(j-6.5)*.61,-7.9,1.5,.27,.53,.06,titanium)
            box('Lead',x+(j-6.5)*.61,y+a,-7.9,.27,1.5,.53,.06,titanium)

def screw(x,y,z):
    ring('Insert',x,y,z-.05,1.5,2.38,.18,titanium)
    disk('Cap',x,y,z+.04,1.83,.52,ink,.18)
    ring('Turned rim',x,y,z+.53,1.49,1.62,.038,housing)
    for a in [.28,.28+pi/2]:
        box('Cross slot',x,y,z+.559,.49,2.22,.041,.14,black).rotation_euler.z=a

# Stationary exposed blower with backward-swept vanes and a machined hub.
disk('Scroll pan',CX,0,-7.87,26.55,1.58,ink)
disk('Impeller plate',CX,0,-6.29,24.27,.39,rotor)
ring('Scroll wall',CX,0,-7.,25.,26.5,7.52,housing,.19)
ring('Turned lip',CX,0,.51,25.23,25.42,.03,titanium)
ring('Inner seat',CX,0,-5.91,23.45,24.22,.33,rotor)
for a in np.deg2rad([45,134,224,313]):
    x,y=CX+28.1*cos(a),28.1*sin(a)
    disk('Mount boss',x,y,-7.9,3.52,7.88,housing,.27)
    screw(x,y,0.)
for j in range(BLADES):
    rings=[]
    for r in np.linspace(HUB-.23,R,30):
        z=blade_z(r)
        row=[]
        for u,v in [(-.31,-6.02),(.31,-6.02),(.31,z-.12),(.28,z-.043),
                    (.2,z),(-.2,z),(-.28,z-.043),(-.31,z-.12)]:
            theta=j*PITCH+blade(r)+u/r+.020*(v-z)/6.
            row.append((CX+r*cos(theta),r*sin(theta),v))
        rings.append(row)
    mesh('Swept impeller vane',rings,sides(len(rings),8),rotor)
disk('Rotor bell',CX,0,-6.,HUB,6.23,rotor,.44)
ring('Hub rim',CX,0,.21,7.94,8.18,.095,housing)
disk('Spindle cover',CX,0,.207,7.47,.109,ink)
for r in np.arange(2.2,7.37,.29):
    ring('Turning',CX,0,.315,r,r+.042,.016,rotor)
ring('Bearing seat',CX,0,.306,1.46,1.97,.073,copper)
disk('Spindle',CX,0,.31,1.42,.091,titanium)
disk('Axle',CX,0,.398,.87,.039,steel)

# A folded fin pack, two flattened copper heat pipes, and metal saddles.
box('Duct base',24.,0,-7.89,20.,46.,2.29,1.3,ink)
for y in FINS:
    box('Stamped cooling fin',XFIN,y,-5.6,WIDTH,.326,5.6,.10,finmat,.071)
    box('Return fold',XFIN,y+.3,-5.6,WIDTH,.68,.31,.06,housing)
for y in [-22.55,22.55]:
    box('End plate',24.5,y,-5.67,16.5,.89,5.77,.18,housing)
box('Brazed collector',34.,0,-5.8,2.9,45,5.7,.32,copper)
for j in range(2):
    x=34.55+5.3*j
    y=-30.-5.3*j
    cord('Flattened heat pipe',[(x,21,-2.42),(x,0,-2.42),(x,y+10,-2.42),
         (x-3,y+2.9,-2.42),(x-12,y,-2.42),(-14,y,-2.42),(-32,y,-2.42),
         (-50,y-3,-2.42),(-72,y-20,-2.42)],2.54,copper,.55)
    disk('Crimp',x,21.,-3.84,2.5,2.79,copper,.51)
for x in [-24,19]:
    box('Saddle',x,-32.65,-1.11,4.4,17,.51,.53,housing)
    for y in [-39.25,-26.05]:
        disk('Standoff',x,y,-7.9,2.1,6.83,ink)
        screw(x,y,-.6)
for j,m in enumerate([black,orange,cream,black]):
    cord('PWM harness',[(-36,13+j*.78,-5.7),(-41,17+j*.79,-4.9),
         (-42,23+j*.75,-4.9),(-32,27+j*.79,-5.8),(-21,27+j*.79,-5.8)],.4,m)
box('JST header',-19,28.25,-7.89,5.5,5.9,3.45,.28,cream)
for j in range(4):
    box('Socket',-18.,26.42+1.21*j,-4.47,2.1,.76,.056,.06,housing)

# End frame and populated board at the back of the macro shot.
box('Work mat',0,0,-18,1100,1100,4,21,ink)
box('Rear rail',0,56,-10,172,5.5,10.8,1.3,housing)
box('Rail gasket',0,52.9,-7.9,172,1.2,6.6,.4,black)
for x in range(-64,65,16):
    box('DRAM surround',x,45,-7.9,15.,11.8,.06,.39,cream)
    box('Keepout',x,45,-7.83,14.7,11.5,.062,.34,pcb)
    box('BGA pins',x,45,-7.77,13.3,10.3,.44,.46,ink)
    box('DRAM',x,45,-7.36,14.1,11.,1.66,.51,chip)
    disk('Orientation mark',x-5.58,41.,-5.7,.41,.036,housing)
    disk('Fastener',x,56.,.81,1.2,.22,ink)
for x,y in [(-42,1),(-41,-18),(-28,23),(5,26),(34,27),(48,15),(-41,-26)]:
    for i in range(3):
        a=x+i*1.52
        disk('Test pad',a,y,-7.88,.61,.09,gold,.03,24)
        disk('Drill',a,y,-7.79,.19,.02,ink,.01,24)
for i in range(14):
    x=-40.65-i*.42
    y=-8.+i*.83
    cord('Signal',[(x,18,-7.897),(x,y+3,-7.897),(x+2,y,-7.897),
         (x+7,y-5,-7.897),(x+16,y-5,-7.897)],.097,trace,.45)
for i in range(12):
    x=3+i*.56
    cord('Data',[(x,38,-7.897),(x,31,-7.897),(x+.7,29,-7.897),
         (x+6.,23,-7.897),(x+6.,16,-7.897)],.119,trace,.44)
for x,y in [(-40,6),(-41,-15),(-31,25),(25,26),(5,32)]:
    for i in range(4):
        box('Silkscreen stripe',x+i*.53,y,-7.88,.23,1.2,.052,.07,cream)
for j in range(5):
    x=-43.45
    y=-10+j*4.8
    box('Power choke',x,y,-7.89,5.4,4.1,3.,.32,housing)
    for a in [-1,1]:
        box('Choke lug',x+2.32*a,y,-7.894,.93,3.88,2.77,.12,titanium)
    disk('Index pin',x-1.52,y-1.14,-4.88,.22,.028,ink)
box('Exhaust duct',13.5,0,-7.8,7.,37.,1.94,.6,ink)
for y in [-17.6,17.6]:
    box('Air guide',11.,y,-6.03,10.5,.72,5.73,.24,housing)
# Open, rounded rectangular mouth. Its inner contour is the solver aperture.
tool=obj('Vacuum wand')
tool.rotation_euler.x=-np.arctan2(AXIS[1],AXIS[2])
def fitting(name,rows,ma,lid=False):
    ob=rect(name,0,0,rows,ma,lid)
    ob.parent=tool
    return ob
w,h,r=2*HALF_X,2*HALF_Q,CORNER
fitting('Interior',[(12.,6.,2.6,29.),(15.8,7.5,2.1,17.),(w,h,r,1.8),(w,h,r,.15)],black)
fitting('Elastomer rim',[(w,h,r,.15),(w+.1,h+.1,r,.04),(w+.32,h+.32,r+.16,0.),
        (w+1.47,h+1.47,r+.72,0.),(w+1.73,h+1.73,r+.86,.075),
        (w+1.86,h+1.86,r+.92,.22),(19.16,8.41,2.41,2.2),(19.,8.3,2.34,2.42)],rubber)
fitting('Throat',[(19.,8.3,2.34,2.3),(19.,8.3,2.34,3.),(18.9,8.4,2.35,6.),
        (18.1,9.7,3.,16.),(17.,13.5,5.9,27.),(16.8,15.7,7.68,32.),(16.85,16.1,7.94,36.)],case)
fitting('Tip seam',[(19.03,8.34,2.35,2.39),(19.18,8.52,2.39,2.48),
        (19.18,8.52,2.39,2.84),(19.,8.32,2.37,2.91)],copper)
for a in [-1,1]:
    for j in range(4):
        ob=box('Grip flutes',a*4.84,-4.58-j*.135,12.+j*1.72,3.45,.68,.62,.22,rubber)
        ob.parent=tool
fitting('Shadow',[(12.,7.,2.6,28.9),(12.,7.,2.6,31.)],black,True)
for name,rz,m in [
    ('Bayonet',[(8.6,34),(8.92,34.4),(8.92,36.1),(9.26,36.38),(9.3,42.)],ink),
    ('Lock indicator',[(9.,36.),(9.38,36.2),(9.38,37.32),(9.23,37.5)],orange),
    ('Collar',[(9.,41.),(10.5,42.),(11.,43.),(11.,46.)],titanium),
    ('Grip',[(10.6,45.),(11.6,45.7),(12.,49.),(15.,69.),(15.,112.)],rubber)]:
    spun(name,0,0,rz,m).parent=tool

# Each irregular grain and each tuft has one simulated parent.
dustm=[mat('Dust',c,.9) for c in [(.24,.204,.159),(.29,.261,.227),(.47,.437,.39),
        (.42,.383,.318),(.153,.143,.128),(.58,.54,.465)]]
N=len(props)
rad=props[:,0]
base=np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
V=(base[None,:,:]+rng.normal(0,.14,(N,6,3)))*rad[:,None,None]
V[:,:,0]*=rng.uniform(1.05,2.,(N,1))
V[:,:,1]*=rng.uniform(.66,1.3,(N,1))
V*=.76
ang=rng.uniform(0,pi,(N,1))
V[:,:,0],V[:,:,1]=V[:,:,0]*np.cos(ang)-V[:,:,1]*np.sin(ang),V[:,:,0]*np.sin(ang)+V[:,:,1]*np.cos(ang)
faces=np.array([(i,(i+1)%4,4) for i in range(4)]+[((i+1)%4,i,5) for i in range(4)])
dust=mesh('Pollen and dust',V,(faces[None,:,:]+6*np.arange(N)[:,None,None]).reshape(-1,3).tolist(),
          dustm,True,np.repeat(rng.integers(0,len(dustm),N),8))
parents=np.flatnonzero(lint)
ids=np.repeat(parents,rng.choice([1,3,7,13],len(parents),p=[.29,.33,.26,.12]))
K,L=len(ids),10
s=np.linspace(-1,1,L)[None,:]
ang=rng.uniform(0,2*pi,(K,1))
phase=rng.uniform(0,2*pi,(K,1))
extent=np.clip(rng.lognormal(.11,.55,(K,1)),.34,2.93)
cross=extent*(np.sin(phase+4.*s)-np.sin(phase))*.19
xx=s*extent*np.cos(ang)+cross*np.sin(ang)
yy=s*extent*np.sin(ang)-cross*np.cos(ang)
curl=np.stack([xx,yy,extent*.29*np.abs(np.sin(phase+4*s))],axis=-1)
def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
d=np.gradient(curl,axis=1)
a=norm(np.cross(d,[0,0,1]))
e=norm(np.cross(d,a))
theta=np.arange(4)[None,None,:,None]*(pi/2)
radius=rng.uniform(.014,.041,(K,1))*(1.-.58*s*s)
tubes=curl[:,:,None,:]+radius[:,:,None,None]*(np.cos(theta)*a[:,:,None,:]+np.sin(theta)*e[:,:,None,:])
tubes=tubes.reshape(K,-1,3)
faces=np.array(sides(L,4,False))[None,:,:]+4*L*np.arange(K)[:,None,None]
tufts=mesh('Curled lint',tubes,faces.reshape(-1,4).tolist(),dustm,True,
           np.repeat(rng.integers(0,len(dustm),K),4*(L-1)))

def aim(ob,pos,look):
    ob.location=pos
    ob.rotation_euler=(Vector(look)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
def area(pos,color,power,w,h):
    l=b.data.lights.new('Diffusion panel','AREA')
    l.shape='RECTANGLE'
    l.size=w
    l.size_y=h
    l.energy=power
    l.color=color
    aim(obj('Panel',l),pos,(0,0,0))
area((-84.,56.,72.),(1.,.845,.69),312000,63,39)
area((38.,-65.,93.),(.76,.867,1.),123000,106,68)
area((68.,59.,26.),(.72,.857,1.),83500,17,62)
area((-40.,-69.,22.),(1.,.868,.757),29000,16,55)
cam=obj('Macro',b.data.cameras.new('100 mm'))
SC.camera=cam
cam.data.lens=79.
cam.data.clip_end=1500
cam.data.dof.use_dof=True
cam.data.dof.aperture_blades=9

def camera(i):
    x,y,z,_=motion[i]
    if i<44:
        f=i/44
        target=(-2.-12.*f,-2.+.22*y,1.5+3*f)
        az,el,dist,ap=18.-14*f,53.-16*f,208.-41*f,.016
    elif i<85:
        f=(i-44)/41
        target=(x*.92,y-3.,5.)
        az,el,dist,ap=-19.+27*f,18.+4*f,99.-10*sin(f*pi),.022
    elif i<132:
        f=(i-85)/47
        target=(-3.+13*f,.33*y,3.)
        az,el,dist,ap=23.-12*f,43.-9*f,170.-24*f,.016
    elif i<169:
        f=(i-132)/37
        target=(x-2.,y-3.,5.)
        az,el,dist,ap=18.-31*f,20.-3*f,97.+7*f,.022
    else:
        f=(i-169)/22
        target=(3.-6*f,2.-3*f,1.4)
        az,el,dist,ap=12.+6*f,47.+6*f,192.+16*f,.016
    az,el=radians(az),radians(el)
    vec=np.array([sin(az)*cos(el),-cos(az)*cos(el),sin(el)])
    aim(cam,np.array(target)+dist*vec,target)
    cam.data.dof.aperture_fstop=ap
    cam.data.dof.focus_distance=dist

frames=range(int(start),int(stop))
for i in frames:
    ts=time.time()
    tool.location=motion[i,:3]
    # Collapse only the faces of particles with verified aperture crossings.
    live=(status[i]<=0)[:,None,None]
    update(dust,X[i,:,None,:]+V*live)
    update(tufts,X[i,ids,None,:]+tubes*live[ids])
    camera(i)
    SC.render.filepath=str(out/('%04d.png'%i))
    b.ops.render.render(write_still=True)
    print('FRAME',i,round(time.time()-ts,2),flush=True)

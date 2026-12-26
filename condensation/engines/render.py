"""OptiX studio. No state integration. Distances supplied in millimetres."""
from pathlib import Path
import sys, os, json, math, hashlib
import bpy
import numpy as np
from mathutils import Vector
from math import sin, cos, pi
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from model import SCENES, LENGTH, FRAMES, N, radius, ease
name,folder,start,end,res,samples=sys.argv[sys.argv.index('--')+1:]
sc=SCENES.index(name)
L=LENGTH[sc]
out=Path(folder)
frames=[int(i) for i in os.environ['STILLS'].split(',')] if os.getenv('STILLS') else range(int(start),int(end))
assert all(0<=i<FRAMES for i in frames)
(out/'frames').mkdir(exist_ok=True)
cfg=json.loads((out/'metrics.json').read_text())
assert cfg['scene']==name
S=.01
rng=np.random.default_rng(31415+sc)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES'
cy=scene.cycles
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.get_devices()
for d in prefs.devices:
    d.use=d.type=='OPTIX'
gpus=[d.name for d in prefs.devices if d.use and d.type=='OPTIX']
assert gpus,'OptiX GPU required'
cy.device='GPU'
cy.samples=int(samples)
cy.use_denoising=True
cy.denoiser="OPTIX"
cy.seed=183
cy.max_bounces=(12,6,7)[sc]
cy.transmission_bounces=(11,5,6)[sc]
cy.diffuse_bounces=2
cy.glossy_bounces=4
cy.sample_clamp_indirect=(10,9,60)[sc]
scene.render.use_persistent_data=True
scene.render.resolution_x=scene.render.resolution_y=int(res)
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=(-.42,-.3,.1)[sc]
scene.world=bpy.data.worlds.new('Ambient')
scene.world.color=((.15,.11,.095),(.26,.33,.38),(.018,.033,.079))[sc]
def vec(p):
    return Vector(p)*S

def obj(label,data,p=(0,0,0),parent=None):
    o=bpy.data.objects.new(label,data)
    scene.collection.objects.link(o)
    o.parent=parent
    o.location=vec(p)
    return o

camera=obj('Macro',bpy.data.cameras.new('Optics'))
scene.camera=camera
camera.data.clip_start=.004
camera.data.clip_end=600
camera.data.dof.use_dof=True
camera.data.dof.aperture_blades=9
def aim(o,p):
    o.rotation_euler=(vec(p)-o.location).to_track_quat('-Z','Y').to_euler()

def shoot(p,target,lens,fstop):
    camera.location=vec(p)
    aim(camera,target)
    camera.data.lens=lens
    camera.data.dof.focus_distance=(vec(target)-camera.location).length
    camera.data.dof.aperture_fstop=fstop/(1000*S)

def light(p,target,size,power,color):
    d=bpy.data.lights.new('Softbox','AREA')
    d.shape='RECTANGLE'
    d.size,d.size_y=size[0]*S,size[1]*S
    d.energy=power
    d.color=color
    o=obj('Softbox',d,p)
    aim(o,target)
    return o

def node(m,typ):
    return m.node_tree.nodes.new('ShaderNode'+typ)

def link(m,a,b):
    m.node_tree.links.new(a,b)

def principled(m):
    return m.node_tree.nodes.get('Principled BSDF')

def mat(label,c,metal=0.,rough=.3,trans=0.,ior=1.48,glow=0.):
    m=bpy.data.materials.new(label)
    m.use_nodes=True
    p=principled(m)
    for k,v in [('Base Color',(*c,1)),('Metallic',metal),('Roughness',rough),
                ('Transmission Weight',trans),('IOR',ior),('Emission Color',(*c,1)),('Emission Strength',glow)]:
        p.inputs[k].default_value=v
    return m

def calc(m,op,a,b,clamp=False):
    n=node(m,'Math')
    n.operation=op
    n.use_clamp=clamp
    for i,x in enumerate((a,b)):
        if isinstance(x,(int,float)):
            n.inputs[i].default_value=x
        else:
            link(m,x,n.inputs[i])
    return n.outputs[0]

def noise(m,mm):
    tex=node(m,'TexNoise')
    tex.inputs['Scale'].default_value=1/(S*mm)
    tex.inputs['Detail'].default_value=3
    link(m,node(m,'TexCoord').outputs['Object'],tex.inputs['Vector'])
    return tex.outputs['Fac']

def bump(m,h,depth):
    n=node(m,'Bump')
    n.inputs['Distance'].default_value=depth*S
    link(m,h,n.inputs['Height'])
    link(m,n.outputs[0],principled(m).inputs['Normal'])

def grain(m,mm,depth):
    bump(m,noise(m,mm),depth)
    return m

def mesh(label,verts,faces,m,p=(0,0,0),smooth=True,parent=None,uv=None):
    me=bpy.data.meshes.new(label)
    if isinstance(faces,np.ndarray):
        v=np.asarray(verts,dtype='f').reshape(-1,3)*S
        f=np.ascontiguousarray(faces,dtype='i')
        me.vertices.add(len(v))
        me.vertices.foreach_set('co',v.ravel())
        me.loops.add(f.size)
        me.loops.foreach_set('vertex_index',f.ravel())
        me.polygons.add(len(f))
        me.polygons.foreach_set('loop_start',np.arange(0,f.size,f.shape[1],dtype='i'))
    else:
        me.from_pydata((np.asarray(verts)*S).tolist(),[],faces)
    me.update()
    me.materials.append(m)
    if smooth:
        me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    if uv is not None:
        tex=me.uv_layers.new()
        tex.data.foreach_set('uv',np.asarray(uv,dtype='f').ravel())
    return obj(label,me,p,parent)

def box(p,d,m,b=0,parent=None):
    x,y,z=np.array(d)*.5
    v=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    o=mesh(m.name,v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m,p,False,parent)
    if b:
        bevel=o.modifiers.new('Edge radius','BEVEL')
        bevel.width=b*S
        bevel.segments=4
        bevel.harden_normals=True
    return o

def tube_faces(n,rings):
    return [(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(rings-1) for i in range(n)]

def lathe(p,profile,m,n=64,wave=None,uv=False,parent=None):
    v=[]
    for z,r in profile:
        for i in range(n):
            a=2*pi*(i/n-.5)
            q=r if wave is None else wave(a,z,r)
            v.append((q*sin(a),-q*cos(a),z))
    faces=tube_faces(n,len(profile))
    coords=None
    if uv:
        coords=[(u/n,min(1.,max(0.,profile[k][0]/L))) for j in range(len(profile)-1) for i in range(n)
                for u,k in ((i,j),(i+1,j),(i+1,j+1),(i,j+1))]
    return mesh(m.name,v,faces,m,p,True,parent,coords)

def cylinder(p,r,h,m,parent=None):
    b=min(r*.08,h*.13)
    return lathe(p,[(-h/2,.001),(-h/2,r-b),(-h/2+b,r),(h/2-b,r),(h/2,r-b),(h/2,.001)],m,48,parent=parent)

def oval(p,d,m,parent=None):
    o=lathe(p,[(sin(a)*d[2],cos(a)*d[0]) for a in np.linspace(-pi/2+.001,pi/2-.001,22)],m,40,parent=parent)
    o.scale.y=d[1]/d[0]
    return o

def path(points,r,m,parent=None):
    c=bpy.data.curves.new('Contour','CURVE')
    c.dimensions='3D'
    c.bevel_depth=r*S
    c.bevel_resolution=3
    s=c.splines.new('BEZIER')
    s.bezier_points.add(len(points)-1)
    for bp,p in zip(s.bezier_points,points):
        bp.co=vec(p)
        bp.handle_left_type=bp.handle_right_type='AUTO'
    c.materials.append(m)
    return obj('Contour',c,parent=parent)

# Chart texture stores thickness in mm, unclipped HDR float
film_maps=[]
def surface():
    m=mat('Chilled surface',((.95,1.,.97),(.77,.88,.93),(.94,.98,1.))[sc],trans=float(sc!=1))
    p=principled(m)
    tex=node(m,'TexImage')
    film_maps.append(tex)
    tex.extension='EXTEND'
    h=tex.outputs['Color']
    # Microdroplet coverage controls scattering independently of resolved drops
    grainy=calc(m,'ADD',.5,noise(m,(2.,3.,6.)[sc]))
    cov=calc(m,'MULTIPLY',calc(m,'MULTIPLY',h,(210.,164.,240.)[sc]),grainy,True)
    rough=calc(m,'ADD',(.038,.008,.016)[sc],calc(m,'MULTIPLY',cov,(.087,.41,.115)[sc]))
    link(m,rough,p.inputs['Roughness'])
    if sc==1:
        link(m,calc(m,'SUBTRACT',1.,calc(m,'MULTIPLY',.55,cov)),p.inputs['Metallic'])
    bump(m,calc(m,'ADD',calc(m,'MINIMUM',h,.36),calc(m,'MULTIPLY',.005,cov)),(5.75,1.6,2.1)[sc])
    return m

def pane(m):
    a=L*.5
    vertices=[(-a,0,-a),(a,0,-a),(a,0,a),(-a,0,a)]
    mesh('Pane',vertices,[(0,1,2,3)],m,smooth=False,uv=[(0,0),(1,0),(1,1),(0,1)])

water=mat('Water',(.992,.998,1.),rough=.024,trans=1,ior=1.333)
water_nodes=water.node_tree
# Avoid black shadow spots from unresolved specular caustics
mix=node(water,'MixShader')
link(water,node(water,'LightPath').outputs['Is Shadow Ray'],mix.inputs[0])
link(water,principled(water).outputs[0],mix.inputs[1])
link(water,node(water,'BsdfTransparent').outputs[0],mix.inputs[2])
link(water,mix.outputs[0],water_nodes.nodes['Material Output'].inputs[0])
ztable=np.linspace(0,215,4301)
rtable=np.array([radius(z) for z in ztable])
stable=np.gradient(rtable,ztable)
def droplets(a,ids,lo,hi,n,k):
    rad=np.cbrt(a[:,2]*.78175)
    sel=(rad>=lo)&(rad<hi)
    if sc==0:
        sel&=(abs(a[:,0])<70)&(a[:,1]>-L*.5+3)
    if not sel.any():
        return None
    x,y,q,speed=a[sel].T[:,:,None]
    r=rad[sel,None]
    phase=ids[sel,None]*2.39996
    angle=np.tile(np.arange(n)*2*pi/n,k+2)[None,:]
    polar=np.repeat(np.r_[1.0,np.linspace(1.,.018,k+1)],n)[None,:]*1.22145
    rho=np.sin(polar)/sin(1.22145)
    h=(np.cos(polar)-cos(1.22145))/sin(1.22145)
    h[:,:n]=-.026
    stretch=1+.39*speed/118+.07*np.sin(phase)
    rim=1+rho*(.038*np.sin(3*angle+phase)+.021*np.cos(5*angle-phase))
    u=r*rho*rim*np.cos(angle)/stretch
    v=r*rho*rim*np.sin(angle)*stretch
    h=h*r+.006
    if sc==0:
        z=y+L/2
        slope=np.interp(z,ztable,stable)
        norm=np.sqrt(1+slope*slope)
        z=z+v/norm
        base=np.interp(z,ztable,rtable)
        th=x/32+u/base
        R=base+h/norm
        pts=(R*np.sin(th),-R*np.cos(th),z-h*slope/norm)
    elif sc==1:
        pts=(x+u,-h,y+v)
    else:
        pts=(x-u,h,y+v)
    xyz=np.stack(pts,axis=-1)
    # Close ends with quad fans; share ring vertices along the refractive flank
    pattern=tube_faces(n,k+2)
    for i in range(1,n-2,2):
        pattern.append((0,i+2,i+1,i))
        pattern.append(tuple((k+1)*n+j for j in (0,i,i+1,i+2)))
    faces=np.array(pattern,'i')[None,:,:]+(np.arange(len(r),dtype='i')*(k+2)*n)[:,None,None]
    return mesh('Caps',xyz,faces.reshape(-1,4),water)

def cola():
    glass=surface()
    # Closed glass shell with a heavy heel
    body=[(0,.001),(0,21)]+[(z,radius(z)) for z in np.linspace(0,215,305)]
    body+=[(215,10)]+[(z,radius(z)-2.3) for z in np.linspace(214,8,270)]+[(8,.001)]
    lathe((0,0,0),body,glass,192,uv=True)
    soda=mat('Caramel',(.53,.115,.021),rough=.036,trans=.94,ior=1.335)
    absorption=node(soda,'VolumeAbsorption')
    absorption.inputs['Color'].default_value=(.5,.08,.018,1)
    absorption.inputs['Density'].default_value=8.0
    link(soda,absorption.outputs[0],soda.node_tree.nodes['Material Output'].inputs['Volume'])
    lathe((0,0,0),[(8.04,.001)]+[(z,radius(z)-2.34) for z in np.linspace(8.05,190,200)]+
          [(189.55,8.9),(189.3,7.3),(189.3,.001)],soda,144)
    foam=mat('Carbonation',(.84,.51,.24),rough=.19,trans=.71)
    for i in range(85):
        a=rng.uniform(0,2*pi)
        r=rng.uniform(.12,.68)
        oval((9*sin(a),9*cos(a),189.6+rng.uniform(-.08,.21)),(r,r,r*.91),foam)
    enamel=grain(mat('Lacquered crown',(.52,.009,.004),.45,.23),.45,.004)
    lathe((0,0,0),[(208,13.9),(207.9,15.2),(208.4,15.6),(211,15.1),(213,14.95),
                  (215.6,14.83),(216.25,14.43),(216.55,13.4),(216.55,.001)],enamel,252,
          lambda a,z,r:r+(.5+.5*cos(21*a))**2*1.28*ease((216-z)/6))
    band=mat('Rolled nickel',(.74,.53,.23),.9,.19)
    lathe((0,0,0),[(207.86,15.14),(208.2,15.46)],band,252,
          lambda a,z,r:r+(.5+.5*cos(21*a))**2*1.28)
    # Fine inset ridges around the glass foot
    for z in (7,9,11,13):
        lathe((0,0,0),[(z+u,radius(z+u)+w) for u,w in [(-.45,-.03),(0,.18),(.45,-.03)]],water,128)
    slate=grain(mat('Wet basalt',(.029,.012,.009),.12,.21),2,.04)
    box((0,0,-5),(2000,2000,10),slate)
    # Backlit frosted sweep with graded warm centre
    wall=mat('Persimmon',(.022,.003,.001),rough=.86)
    tc=node(wall,'TexCoord')
    dist=node(wall,'VectorMath')
    dist.operation='DISTANCE'
    link(wall,tc.outputs['Object'],dist.inputs[0])
    dist.inputs[1].default_value=(.13,0,-.33)
    power=calc(wall,'POWER',calc(wall,'SUBTRACT',1,calc(wall,'MULTIPLY',dist.outputs['Value'],.35),True),3)
    principled(wall).inputs['Emission Color'].default_value=(1,.154,.024,1)
    link(wall,calc(wall,'MULTIPLY',power,5.4),principled(wall).inputs['Emission Strength'])
    box((0,275,124),(1600,3,1300),wall)
    ice=grain(mat('Cracked ice',(.8,.94,.98),rough=.13,trans=.94,ior=1.31),5,.59)
    for x,y,z in [(-63,-4,17),(56,15,20),(91,45,19),(-84,38,20),(-39,-28,8),(74,-39,13)]:
        b=box((x,y,z),(z*2.18,z*1.95,z*2),ice,z*.31)
        b.rotation_euler.z=rng.uniform(-.72,.72)
    for i in range(58):
        x,y=rng.uniform(-100,100),rng.uniform(-90,50)
        if math.hypot(x,y)>34:
            r=rng.uniform(.45,3.3)
            oval((x,y,.05),(r*1.2,r,.6*r),water)
    light((-108,-78,147),(0,0,90),(35,255),30,(.85,.95,1))
    light((117,61,130),(0,0,110),(36,224),57,(1,.53,.21))
    light((-82,82,106),(0,0,95),(23,240),36,(1,.83,.56))
    light((25,-26,315),(0,0,130),(140,85),38,(1,.8,.61))
    light((100,-100,153),(0,0,95),(18,153),9,(.67,.8,1))
    light((-61,-49,202),(0,0,101),(54,21),9,(.78,.92,1.))

def bathroom():
    pane(surface())
    # Reflected vanity, with enamel subway tiles, window and brass fixtures
    grout=mat('Grout',(.18,.23,.21),rough=.8)
    brass=mat('Satin brass',(.83,.49,.17),.85,.21)
    ceramic=mat('Porcelain',(.77,.77,.68),rough=.19)
    oak=grain(mat('Walnut',(.19,.068,.028),rough=.47),6,.18)
    box((0,-1095,0),(3000,30,2100),grout)
    tiles=[mat('Jade glaze',(.021*k,.14*k,.127*k),.12,.2) for k in (.75,.88,1.,1.11,1.24)]
    for i in range(-6,7):
        for j in range(-4,5):
            box((77*i,-1074,155*j),(74,12,152),tiles[int(rng.integers(len(tiles)))],2)
    for i in range(20):
        box((194+18*i,-1050,0),(16,40,1420),oak,2)
    win=mat('Opal daylight',(.74,.92,1.),glow=4)
    box((-410,-1030,90),(307,9,900),win)
    for i in range(5):
        box((-562+76*i,-1020,90),(7,16,900),brass,1)
    box((-410,-1019,50),(307,17,7),brass)
    box((0,-829,-180),(2120,470,63),oak,5)
    box((0,-829,-138),(2120,470,28),grain(mat('Travertine',(.43,.374,.27)),16,.2),4)
    lathe((3,-795,-124),[(0,64),(4,89),(50,139),(52,137),(48,128),(10,76),(9,.01)],ceramic)
    path([(18,-992,-124),(18,-992,18),(18,-968,55),(18,-919,64),(18,-875,50),(18,-862,26)],9,brass)
    cylinder((18,-992,-106),16,36,brass)
    cylinder((18,-862,25),10,17,brass)
    opal=mat('Pendant', (1,.62,.25),rough=.24,glow=4.4)
    for x,z in ((110,115),(-211,203)):
        cylinder((x,-934,z+298),2,530,brass)
        cylinder((x,-934,z+40),11,24,brass)
        oval((x,-934,z),(35,35,35),opal)
    amber=mat('Amber soap',(.186,.046,.009),.14,.15)
    for x,r,h,m in [(-149,27,108,amber),(-206,21,81,ceramic),(165,18,86,amber)]:
        y=-910
        lathe((x,y,-124),[(0,.1),(0,r-2),(5,r),(h-11,r),(h-5,r*.89),(h,9),(h+6,9)],m)
        cylinder((x,y,h-117),10,12,brass)
        cylinder((x,y,h-105),4,17,brass)
        box((x+8,y,h-96),(29,8,4),brass,1)
    leaf=mat('Eucalyptus',(.039,.195,.083),rough=.38)
    cylinder((223,-850,-73),45,105,ceramic)
    for i in range(11):
        x=rng.uniform(126,325)
        y=rng.uniform(-923,-794)
        z=rng.uniform(55,212)
        path([(223,-850,-28),((223+x)*.5,y,z*.71),(x,y,z)],1.5,leaf)
        for j in range(4):
            o=oval((x+(223-x)*.15*j,y,z-21*j),(12,4,25),leaf)
            o.rotation_euler.y=(-1)**j*.87
    light((-361,-637,290),(0,-980,0),(456,465),185,(.76,.92,1))
    light((156,-677,272),(90,-998,-76),(177,85),95,(1,.58,.25))
    light((-126,-82,130),(0,0,0),(95,132),17,(.79,.91,1))
    light((135,-43,45),(0,0,0),(46,164),11,(1,.75,.44))

def glove():
    # Local axes along the digit, across it, and toward the lens.
    hand=obj('Index contact',None)
    hand.rotation_euler.y=.115
    m=grain(mat('Petrol nitrile',(.014,.126,.159),rough=.43),.36,.017)
    principled(m).inputs['Sheen Weight'].default_value=.16
    def xyz(t,u,d):
        return (.762*t+.647*u,-d,-.647*t+.762*u)
    # Dorsal arch, distal pulp flattened at the glass, interphalangeal folds
    stations=np.array([[-11,.12,7,7.1],[-10,4,3.9,11.2],[-8,7,.82,14.2],
        [-6,8.6,.1,16.35],[-2,9.9,.04,18.6],[3,10,.05,19.6],[8,9.3,.12,20.6],
        [13,8.67,2.7,21.9],[19,8.9,5.7,23.8],[24,9.54,7.45,26.9],
        [29,9.4,9.1,29],[37,9.02,13,33.2],[45,9.6,16.7,37.5],
        [50,10.45,18,41.55],[57,10.04,21,43.8],[65,10.62,24,47.5],
        [77,11.4,28,52.6],[90,13,33,62],[113,14,37,71]])
    v=[]
    n=72
    for t in np.linspace(-11,113,355):
        r,bot,top=[np.interp(t,stations[:,0],col) for col in stations.T[1:]]
        for j in range(n):
            a=2*pi*j/n
            w=sin(a)
            wr=0.
            for c in (20.6,22.9,25.6,46.1,49.2,52.7,55.4):
                offset=t-c-.82*sin(a*2+c*.4)-1.25*cos(a)+.24*sin(a*6+c)
                wr+=.16*math.exp(-offset**2/2.6)-.39*math.exp(-offset**2/.36)
            depth=bot+(top-bot)*(.5+.5*w)
            if w<0:
                depth=bot+(top-bot)*.5*((1+w)**(1+2.6*ease((13-t)/7)))
            # Nitrile stretched across the nail bed
            nail=ease((t+8)/5)*ease((12-t)/4)*ease((w-.5)/.25)
            depth+=wr*w-.56*nail*w
            v.append(xyz(t,(r+wr)*cos(a),depth))
    finger=mesh('Distal phalanx',v,tube_faces(n,355),m,parent=hand)

    # Folded remaining fingers nest against the palm
    for j in range(3):
        u=-18-j*18
        o=oval(xyz(66+j*4,u,36+j*3),(11,14,23-j*2),m,hand)
        o.rotation_euler.y=-.85
        path([xyz(64+j*4,u,35+j*3),xyz(76+j*4,u,50),xyz(95,u,56)],9.7-j*.43,m,hand)
    palm=oval(xyz(113,-26,52),(39,22,50),m,hand)
    palm.rotation_euler.y=-.88
    thumb=oval(xyz(84,9,49),(13,13,27),m,hand)
    thumb.rotation_euler.y=-.56
    return hand

def street():
    # Laminated pane, rear interface and wet exterior
    front=surface()
    a=L/2
    mesh('Wet face',[(-a,0,-a),(-a,0,a),(a,0,a),(a,0,-a)],[(0,1,2,3)],front,
         smooth=False,uv=[(0,0),(0,1),(1,1),(1,0)])
    inside=mat('Laminated glass',(.94,.99,1.),rough=.009,trans=1.,ior=1.48)
    mesh('Cabin',[(-a,-3,-a),(a,-3,-a),(a,-3,a),(-a,-3,a)],[(0,1,2,3)],inside,smooth=False)
    rubber=grain(mat('Graphite rubber',(.009,.013,.018),rough=.5),.72,.044)
    arm=grain(mat('Black anodised steel',(.044,.059,.078),.74,.24),.37,.012)
    alloy=mat('Spring steel',(.183,.218,.27),.88,.25)
    root=obj('Wiper axis',None,(0,-0.,-285))
    # Local z runs from the motor up the blade
    box((0,1.32,302.5),(4.5,2.62,445),rubber,.41,root)
    box((0,4.6,302.5),(2.1,4.2,445),rubber,.44,root)
    box((0,6.68,302.5),(10,3.16,445),rubber,.56,root)
    box((0,8.85,302.5),(12.5,1.75,443),alloy,.53,root)
    box((0,12.57,302.5),(13.5,6.7,443),arm,1.63,root)
    box((-3.8,16,302.5),(5.2,5.23,441),rubber,1.4,root)
    for z in (85,152,222,380,451,520):
        box((0,12.3,z),(16.8,13,7),arm,.97,root)
    box((0,19,291),(21,23,51),rubber,3.1,root)
    box((0,28,291),(23,20,37),arm,3.6,root)
    for side in (-1,1):
        o=cylinder((side*11.8,26,288),5,2.35,alloy,root)
        o.rotation_euler.y=pi/2
    o=box((14,31,159),(16,12,255),arm,2,root)
    o.rotation_euler.y=-.107
    # Wet asphalt and an avenue of glazing, traffic and receding light sources
    tar=grain(mat('Rain polished asphalt',(.013,.024,.041),.51,.161),145,1.75)
    roadpaint=mat('Lane markings',(.39,.42,.45),.28,.28)
    box((0,17800,-1150),(18500,38000,100),tar)
    for side in (-1,1):
        for j in range(9):
            box((side*1580,2100+3800*j,-1098),(84,2020,3),roadpaint)
    lamps=[mat('Sodium',(1,.36,.06),glow=13),mat('Cool LED',(.38,.75,1.),glow=11),
           mat('Cafe',(1,.69,.3),glow=4.5),mat('Window',(.15,.38,.74),glow=2.2)]
    wall=mat('Blue hour',(.028,.058,.109),.25,.43,glow=.29)
    poles=mat('Posts',(.014,.027,.045),.4,.23)
    for side in (-1,1):
        for j in range(5):
            d=6700+5200*j
            x=side*4150
            box((x,d,3960),(1630,5100,10400),wall,45)
            for row in range(6):
                for k in range(6):
                    if rng.random()<.56:
                        box((side*3322,d+770*(k-2.5),410+1240*row),
                            (24,495,505),lamps[int(rng.integers(4))])
            x=side*2620
            path([(x,d,-1100),(x,d,1790),(x*.97,d,2160),(x*.79,d,2250)],36,poles)
            oval((x*.79,d,2220),(168,89,67),lamps[j%2])
    # Traffic signals
    red=mat('Brake', (1,.008,.002),glow=12.)
    green=mat('Go',(.002,1,.58),glow=7.8)
    for x,y,z,c in [(-1090,7280,1030,green),(1710,9460,1310,red),(-2480,10500,1070,green)]:
        box((x,y,z),(272,184,684),poles,51)
        oval((x,y-98,z+(-203 if c==green else 203)),(83,37,83),c)
    paint=mat('Midnight paint',(.016,.031,.049),.73,.17)
    wind=mat('Tint',(.017,.037,.064),.5,.09)
    white=mat('Projector',(.83,.92,1.),glow=25.)
    for x,y,back in [(430,4870,True),(-1880,7480,False),(2850,9100,True),(-910,14600,False),(30,18900,True)]:
        box((x,y,-594),(1660,3400,660),paint,162)
        box((x,y, -204),(1420,1940,515),wind,209)
        z=-439 if back else -547
        for side in (-1,1):
            box((x+side*568,y-1700,z),(312,77,87),red if back else white,34)
            box((x+side*706,y-885,-865),(244,519,474),poles,65)
        if back:
            box((x,y-999,-35),(397,53,34),red,13)
    light((-255,132,230),(0,0,0),(95,590),48,(.32,.64,1))
    light((328,141,94),(0,0,0),(155,372),51,(1,.28,.071))
    light((0,4100,3700),(0,5300,-800),(3200,3360),4600,(.32,.58,1))
    return root

if sc==0:
    cola()
elif sc==1:
    bathroom()
    tool=glove()
else:
    tool=street()
if sc and not cfg['config']['WIPE']:
    for o in tool.children_recursive:
        o.hide_render=True

def update(data,i):
    t=i/(FRAMES-1)
    u=ease(t)
    x,y,r,lift=data['pose']
    if sc==0:
        # Smooth approach in logarithmic magnification, tracking the glass.
        zoom=ease(min(1.,1.13*t))
        a=-.209+.44*u
        z=108+8*sin(pi*t)-24*u
        R=radius(z)+.22
        distance=R+489*math.exp(-1.49*zoom)
        shoot((distance*sin(a),-distance*cos(a),z+30*(1-zoom)+1.2),
              (R*sin(a),-R*cos(a),z),76,14+10*zoom)
    elif sc==1:
        tool.location=vec((x,-lift-1.8*(1.-r/9.6),y-.49*lift))
        shoot((-18+34*u,-313+15*u,9-13*u),(-4+8*u,0,2-5*u),77,23)
    else:
        tool.rotation_euler.y=r
        shoot((-19+33*u,-464+24*u,5-16*u),(0,0,-7+12*u),54,4.2)
    rgba=np.ones((N,N,4),'f')
    rgba[:,:,:3]=data['film'][:,:,None]
    # A unique image datablock forces a Cycles texture refresh under
    # persistent data, including when STILLS skips or reorders frames.
    old=film_maps[0].image
    film=bpy.data.images.new('Water mm %04d'%i,width=N,height=N,float_buffer=True)
    film.colorspace_settings.name='Non-Color'
    film.pixels.foreach_set(rgba.ravel())
    film.update()
    for tex in film_maps:
        tex.image=film
        tex.id_data.update_tag()
    if old is not None:
        bpy.data.images.remove(old)
    # Adaptive tessellation based only on physical cap size
    meshes=[]
    cutoff=(.081,.074,.117)[sc]
    for lo,hi,n,k in [(cutoff,.35,8,2),(.35,.82,12,3),(.82,1000,18,5)]:
        o=droplets(data['beads'],data['ids'],lo,hi,n,k)
        if o is not None:
            meshes.append(o)
    return meshes

metadata=dict(scene=name,gpus=gpus,engine='CYCLES/OPTIX',samples=int(samples),width=int(res),
              blender=bpy.app.version_string,seed=cy.seed,art_seed=31415+sc,
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),frames=list(frames))
(out/f'render_{int(res)}_{frames[0]:04d}.json').write_text(json.dumps(metadata,indent=2))
for i in frames:
    with np.load(out/f'{i:04d}.npz') as data:
        caps=update(data,i)
    scene.render.filepath=str(out/'frames'/f'{i:04d}.png')
    bpy.ops.render.render(write_still=True)
    for o in caps:
        me=o.data
        bpy.data.objects.remove(o,do_unlink=True)
        bpy.data.meshes.remove(me)

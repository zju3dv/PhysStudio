"""Read immutable CUDA caches and photograph their surfaces with Blender 4.2."""
import bpy
from mathutils import Vector
import sys, os, json, hashlib
from pathlib import Path
from math import pi, sin, cos, radians
import numpy as np

scene, folder, first, end, width, samples = sys.argv[sys.argv.index('--')+1:]
out = Path(folder)
kind = ('bread','cookie','pancake').index(scene)
frames = range(int(first),int(end))
if os.environ.get('STILLS','').strip():
    frames = [int(v.strip()) for v in os.environ['STILLS'].split(',') if v.strip()]
assert frames and min(frames)>=0 and max(frames)<144
dest = out/'frames'
dest.mkdir(exist_ok=True)
with np.load(out/'reference.npz') as ref:
    assert str(ref['scene']) == scene
    nr, na = map(int,ref['grid'])
    p = ref['p']
    seed = int(ref['seed'])+10
rng = np.random.default_rng(seed)
n = len(p)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = 'CYCLES'
devices = bpy.context.preferences.addons['cycles'].preferences
devices.compute_device_type = 'OPTIX'
devices.get_devices()
for dev in devices.devices:
    dev.use = dev.type=='OPTIX'
gpu = [dev.name for dev in devices.devices if dev.use]
assert gpu, 'OptiX GPU required'
s.cycles.device = 'GPU'
s.cycles.denoiser = 'OPTIX'
s.cycles.use_denoising = True
s.cycles.use_animated_seed = False
s.cycles.use_adaptive_sampling = False
s.cycles.samples = int(samples)
s.cycles.max_bounces = 5
s.cycles.diffuse_bounces = 2
s.cycles.glossy_bounces = 3
s.cycles.sample_clamp_indirect = 3.5
s.render.use_persistent_data = True
s.render.resolution_x = s.render.resolution_y = int(width)
s.render.resolution_percentage = 100
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.compression = 12
s.render.fps = 24
s.view_settings.view_transform = 'AgX'
s.view_settings.look = 'AgX - Medium High Contrast'
s.view_settings.exposure = (-.25,-.24,-.24)[kind]
s.world = bpy.data.worlds.new('Ambient bounce')
s.world.color = (.085,.064,.052) if not kind else (.16,.18,.21)
# One Blender unit represents 100 mm. All geometry helpers below take mm.
U = .01


def graph(name, color, rough=.45, metal=0.):
    global nodes, link, shader
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    link = m.node_tree.links.new
    shader = nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color,1)
    shader.inputs['Roughness'].default_value = rough
    shader.inputs['Metallic'].default_value = metal
    return m


def plug(a, b):
    if isinstance(a,bpy.types.NodeSocket):
        link(a,b)
    elif isinstance(a,tuple):
        b.default_value = (*a,1)
    else:
        b.default_value = float(a)


def attr(name,index='Fac'):
    a = nodes.new('ShaderNodeAttribute')
    a.attribute_name = name
    return a.outputs[index]


def tex(x, scale, detail=3., distortion=0.):
    a = nodes.new('ShaderNodeTexNoise')
    link(x,a.inputs['Vector'])
    a.inputs['Scale'].default_value = scale
    a.inputs['Detail'].default_value = detail
    a.inputs['Roughness'].default_value = .64
    a.inputs['Distortion'].default_value = distortion
    return a.outputs['Fac']


def mathnode(op, a, b, clamp=False):
    m = nodes.new('ShaderNodeMath')
    m.operation = op
    m.use_clamp = clamp
    plug(a,m.inputs[0])
    plug(b,m.inputs[1])
    return m.outputs[0]


def mul(a,b):
    return mathnode('MULTIPLY',a,b)


def add(a,b):
    return mathnode('ADD',a,b)


def remap(a,lo,hi):
    return mathnode('MULTIPLY',add(a,-lo),1./(hi-lo),True)


def mix(w,a,b):
    m = nodes.new('ShaderNodeMixRGB')
    for i,val in enumerate((w,a,b)):
        plug(val,m.inputs[i])
    return m.outputs[0]


def bump(h,mm,strength,normal=None):
    a = nodes.new('ShaderNodeBump')
    a.inputs['Strength'].default_value = strength
    a.invert = mm<0.
    a.inputs['Distance'].default_value = U*abs(mm)
    link(h,a.inputs['Height'])
    if normal is not None:
        link(normal,a.inputs['Normal'])
    return a.outputs['Normal']


def mottled(name, c1,c2, freq,depth,rough,metal=0.,detail=3):
    m = graph(name,c1,rough,metal)
    x = nodes.new('ShaderNodeTexCoord').outputs['Object']
    a = tex(x,freq,detail,.18)
    b = tex(x,160.,2)
    link(mix(remap(a,.27,.74),c1,c2),shader.inputs['Base Color'])
    link(bump(b,depth*.46,.42,bump(a,depth,.38)),shader.inputs['Normal'])
    return m


def bakery():
    m = graph('Porous crust and exposed crumb',(.67,.39,.12))
    x = attr('material_position','Vector')
    opening,lip,dry,gel,toast = [attr(tag) for tag in CHANNELS]
    clouds = tex(x,5.2,4.,.48)
    folds = tex(x,(18.,30.,19.)[kind],3.,.54)
    grain = tex(x,(103.,149.,135.)[kind],3.)
    flecks = tex(x,318.,2.)
    cell = nodes.new('ShaderNodeTexVoronoi')
    cell.inputs['Scale'].default_value = (29.,44.,31.)[kind]
    link(x,cell.inputs['Vector'])
    pit = remap(cell.outputs['Distance'],.225,.066)
    pores = mul(pit,remap(grain,.29,.59))
    irregular = add(mul(add(folds,-.5),.82),mul(add(clouds,-.5),.65))
    hot = add(toast,mul(dry,irregular))
    if kind==0:
        hot = add(mul(hot,.94),add(mul(lip,.19),mul(grain,.06)))
        color = mix(remap(hot,.02,.52),(.72,.50,.265),(.79,.333,.061))
        color = mix(remap(hot,.5,.93),color,(.295,.072,.011))
        color = mix(remap(hot,.89,1.14),color,(.104,.017,.004))
        exposed = mix(remap(add(folds,mul(toast,.32)),.38,.94),(.851,.61,.299),(.535,.246,.061))
        color = mix(opening,color,exposed)
        # Dust clings to raised islands and tears apart near each incision.
        dust = add(add(mul(clouds,.52),mul(folds,.3)),mul(grain,.18))
        flour = mul(remap(dust,.472,.645),remap(add(opening,mul(lip,.87)),.98,.05))
        flour = mul(flour,add(.56,mul(flecks,.62)))
        color = mix(flour,color,(.89,.76,.56))
        rough = add(add(.425,mul(dry,.035)),mul(flour,.32))
        holes = mul(pores,add(.36,mul(opening,.63)))
        normal = bump(folds,.72,.55)
        normal = bump(holes,-.64,.79,normal)
        normal = bump(grain,.29,.66,normal)
        normal = bump(flecks,.095,.37,normal)
    elif kind==1:
        hot = add(mul(hot,.765),mul(lip,.18))
        color = mix(remap(hot,0.,.5),(.707,.446,.209),(.76,.358,.096))
        color = mix(remap(hot,.46,.92),color,(.435,.119,.021))
        color = mix(opening,color,mix(grain,(.143,.032,.006),(.61,.241,.046)))
        color = mix(remap(grain,.62,.802),color,(.89,.59,.24))
        color = mix(remap(flecks,.696,.8),color,(.96,.855,.49))
        rough = add(.33,mul(dry,.235))
        holes = mul(pores,.6)
        normal = bump(folds,.32,.55)
        normal = bump(holes,-.37,.68,normal)
        normal = bump(grain,.183,.57,normal)
        normal = bump(flecks,.071,.33,normal)
    else:
        color = mix(gel,(.769,.619,.345),(.855,.6,.253))
        color = mix(remap(hot,.08,.66),color,(.529,.177,.017))
        color = mix(opening,color,(.349,.158,.044))
        color = mix(mul(lip,.4),color,(.963,.753,.387))
        rough = add(.166,add(mul(gel,.161),mul(dry,.22)))
        holes = mul(pores,mul(gel,.42))
        normal = bump(folds,.181,.29)
        normal = bump(holes,-.364,.68,normal)
        normal = bump(grain,.084,.32,normal)
    color = mix(holes,color,(.132,.041,.009))
    link(color,shader.inputs['Base Color'])
    link(rough,shader.inputs['Roughness'])
    link(normal,shader.inputs['Normal'])
    shader.inputs['IOR'].default_value = 1.42
    shader.inputs['Subsurface Weight'].default_value = (.047,.041,.085)[kind]
    shader.inputs['Subsurface Scale'].default_value = .010
    return m


def geometry(name,vertices,faces,material,smooth=True):
    data = bpy.data.meshes.new(name)
    data.from_pydata((np.asarray(vertices)*U).tolist(),[],faces)
    data.update()
    if smooth:
        data.polygons.foreach_set('use_smooth',np.ones(len(data.polygons),bool))
    obj = bpy.data.objects.new(name,data)
    s.collection.objects.link(obj)
    data.materials.append(material)
    return obj


def move(obj,xyz):
    obj.location = Vector(xyz)*U


def bevel(obj,size):
    mod = obj.modifiers.new('Soft edge','BEVEL')
    mod.width = size*U
    mod.segments = 4
    mod.harden_normals = True


def box(name,xyz,dims,material,edge=0.):
    bpy.ops.mesh.primitive_cube_add(size=1.)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = Vector(dims)*U
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    move(obj,xyz)
    obj.data.materials.append(material)
    if edge:
        bevel(obj,edge)
    return obj


def rod(name,start,stop,r,material):
    v = Vector(stop)-Vector(start)
    bpy.ops.mesh.primitive_cylinder_add(radius=U*r,depth=U*v.length,vertices=32)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = v.to_track_quat('Z','Y').to_euler()
    move(obj,Vector(start)+v*.5)
    obj.data.materials.append(material)
    bevel(obj,min(.5,r*.3))
    return obj


def lathe(name,profile,material,count=192):
    vs = [(r*cos(j*2*pi/count),r*sin(j*2*pi/count),z) for r,z in profile for j in range(count)]
    faces = [(a+j,a+count+j,a+count+(j+1)%count,a+(j+1)%count)
             for a in range(0,len(vs)-count,count) for j in range(count)]
    faces += [tuple(range(count)),tuple(reversed(range(len(vs)-count,len(vs))))]
    return geometry(name,vs,faces,material)


def donut(xyz,r,tube,material,angle=0):
    bpy.ops.mesh.primitive_torus_add(major_radius=U*r,minor_radius=U*tube,
                                    major_segments=160,minor_segments=12,rotation=(angle,0,0))
    obj = bpy.context.object
    move(obj,xyz)
    obj.data.materials.append(material)
    obj.data.polygons.foreach_set('use_smooth',np.ones(len(obj.data.polygons),bool))
    return obj


def crumbs(name,material,locations):
    # A single disconnected mesh for the scattered grit.
    vs, faces = [],[]
    for x,y,z,r in locations:
        base = len(vs)
        for h,k in ((0.,.96),(.59,.79),(.9,.38)):
            for j in range(7):
                t = 2*pi*j/7
                a = r*k*rng.uniform(.72,1.21)
                vs.append((x+a*cos(t),y+a*sin(t),z+r*h*rng.uniform(.7,1.1)))
        for i in (base,base+7):
            for j in range(7):
                a,b = i+j,i+(j+1)%7
                faces.append((a,b,b+7,a+7))
        faces.append(tuple(range(base+14,base+21)))
    geometry(name,vs,faces,material)


def oven():
    enamel = mottled('Enamel',(.012,.015,.02),(.033,.038,.047),3.,.025,.31,.46)
    rack = graph('Brushed nickel',(.196,.188,.172),.36,.9)
    stone = mottled('Cordierite',(.115,.065,.033),(.422,.324,.22),13.,.285,.74,detail=5)
    box('Baking stone',(0,0,-8),(342,282,16),stone,4.)
    box('Rear baffle',(0,247,87),(472,8,368),enamel,4)
    box('Lower liner',(0,0,-71),(472,500,8),enamel)
    for sign in (-1,1):
        box('Side liner',(224*sign,0,92),(8,505,361),enamel,3.)
        for z in (-31,15,61,107,153):
            rod('Shelf guide',(213*sign,-242,z),(213*sign,238,z),5,enamel)
    for k in range(-10,11):
        rod('Grate',(k*19,-202,-18.3),(k*19,215,-18.3),2.3,rack)
    for y in (-198,177,212):
        rod('Cross bar',(-216,y,-24),(216,y,-24),3.5,rack)
    for r in range(27,98,10):
        donut((0,237,85),r,1.47,rack,pi/2)
    for a in range(8):
        rod('Guard brace',(0,234,85),(98*cos(a*pi/4),234,85+98*sin(a*pi/4)),1.65,enamel)
    rod('Fan hub',(0,231,85),(0,238,85),21,enamel)
    glow = graph('Radiant element',(.16,.019,.004),.4,.31)
    shader.inputs['Emission Color'].default_value = (1.,.115,.009,1)
    shader.inputs['Emission Strength'].default_value = 1.25
    for z in (-37,-32):
        rod('Heater',(-215,195,z),(215,195,z),2.05,glow)
    flour = graph('Bench flour',(.71,.60,.45),.82)
    crumbs('Dusting',flour,[(rng.uniform(-157,157),rng.uniform(-129,129),.008,rng.uniform(.12,.74)) for _ in range(1700)])


def tray():
    steel = mottled('Blue steel',(.028,.032,.042),(.096,.084,.072),5.,.06,.32,.8)
    box('Tray',(0,0,-1.95),(174,153,3.),steel,1.43)
    for j in (-1,1):
        box('Rolled lip',(86*j,0,5),(4,155,16.),steel,1.9)
        box('Rolled lip',(0,75*j,5),(173,4,16.),steel,1.9)
    paper = mottled('Baking parchment',(.384,.234,.128),(.686,.527,.347),6.,.058,.61,detail=5)
    N = 136
    x,y = np.meshgrid(np.linspace(-82,82,N),np.linspace(-71,71,N))
    fold = np.maximum(np.abs(x)/82,np.abs(y)/71)
    v = np.clip((fold-.75)*4,0.,1.)
    z = v*(.94+.55*np.sin(.57*x+.24*y)+.38*np.cos(.163*x-.834*y))+v**4*(3.4+1.34*np.sin(.137*x-.071*y)+1.12*np.cos(.06*x+.103*y))
    i = np.arange(N*N).reshape(N,N)[:-1,:-1].ravel()
    paper_obj = geometry('Wrinkled sheet',np.c_[x.ravel(),y.ravel(),z.ravel()],
                         np.c_[i,i+1,i+1+N,i+N].tolist(),paper)
    paper_obj.modifiers.new('Sheet thickness','SOLIDIFY').thickness = .075*U
    walnut = mottled('Walnut',(.043,.016,.007),(.24,.112,.049),4.,.19,.51)
    box('Counter',(0,0,-14),(500,520,20),walnut,2.)
    crumbs('Sugar crystals',graph('Raw sugar',(.69,.372,.123),.44),
           [(rng.uniform(-61,61),rng.uniform(-52,52),.002,rng.uniform(.09,.46)) for _ in range(245)])


def skillet():
    iron = mottled('Seasoned iron',(.009,.010,.011),(.041,.038,.034),53.,.18,.365,.54,detail=4)
    lathe('Cast iron',[(80,0),(84,.08),(87,.68),(90,2),(92,4),(98,18),(101,27),
                       (101.8,28),(103.6,28),(104.5,27),(104.4,25),(96,1),(92,-5),(86,-7)],iron)
    donut((0,0,27.7),102.65,.84,graph('Worn edge',(.12,.104,.088),.31,.8))
    handle = box('Handle',(130,115,35),(147,26,12),iron,5.)
    handle.rotation_euler = (0,-.137,.722)
    oil = graph('Butter',(.168,.074,.012),.104,.21)
    oil_nodes = nodes.new('ShaderNodeTexCoord').outputs['Object']
    link(bump(tex(oil_nodes,43.,2.),.035,.29),shader.inputs['Normal'])
    crumbs('Butter beads',oil,[(r*cos(t),r*sin(t),.002,rng.uniform(.15,.83))
                               for t,r in zip(rng.uniform(0,2*pi,490),rng.uniform(65,83,490))])
    hob = graph('Hob',(.014,.012,.011),.22,.39)
    box('Cooktop',(0,0,-21),(700,700,14),hob,5.)
    donut((0,0,-10.5),80,3.5,iron)


CHANNELS = ('exposure_gap','raised_rim','dryness','gel','toast')


def complete_surface(m):
    # Round the last material ring under, onto the cooking surface.
    rings = [m[:,:3]]
    last = m[-na:,:3]
    for rad,z in ((1.002,.76),(1.,.45),(.992,.18),(.979,.04),(.966,.0)):
        rings.append(last*np.array([rad,rad,z],dtype='f'))
    rings.extend([m[:na,:3].mean(0,keepdims=True),np.zeros((1,3),'f')])
    return np.vstack(rings)


def crust():
    k = np.arange(na)
    i = np.arange(n+na*4)
    j = i-i%na+(i+1)%na
    last = n+4*na
    center = n+5*na
    faces = np.c_[i,i+na,j+na,j].tolist()
    faces.extend([(center,int(v),int((v+1)%na)) for v in k])
    faces.extend([(center+1,last+int((v+1)%na),last+int(v)) for v in k])
    pos = complete_surface(p)
    obj = geometry('Baking surface',pos,faces,bakery())
    d = obj.data
    d.attributes.new(name='material_position',type='FLOAT_VECTOR',domain='POINT')
    d.attributes['material_position'].data.foreach_set('vector',(pos*U).ravel())
    for name in CHANNELS:
        d.attributes.new(name=name,type='FLOAT',domain='POINT')
    return d


def chocolate():
    dark = mottled('Bittersweet',(.015,.0042,.0018),(.081,.022,.008),71.,.056,.329)
    milk = mottled('Couverture',(.047,.011,.004),(.141,.041,.012),67.,.05,.343)
    result = []
    picks = []
    for _ in range(1400):
        x,y = rng.uniform(-28.,28.,2)
        R = rng.uniform(2.46,4.13)
        if np.hypot(x,y)>29.-R or any((x-a)**2+(y-b)**2 < (R+c+.83)**2 for a,b,c in picks):
            continue
        picks.append((x,y,R))
        mat = dark if rng.random()<.79 else milk
        phi = rng.uniform(0,2*pi)
        if rng.random()<.46:
            chip = box('Chopped chocolate',(0,0,0),(1.93*R,1.49*R,R*1.07),mat,.45*R)
            depth = -.031*R
        else:
            chip = lathe('Morsel',[(.05*R,1.03*R),(.18*R,.95*R),(.37*R,.53*R),
                                    (.83*R,.13*R),(.964*R,-.07*R),(R,-.33*R),(.93*R,-.55*R)],mat,22)
            for a in chip.data.vertices:
                a.co.x += .27*max(0.,a.co.z)
            depth = -.274*R
        dist = ((p[:,0]-x)**2+(p[:,1]-y)**2)
        anchor = int(dist.argmin())
        ids = np.where(dist < (.74*R)**2)[0]
        chip.rotation_euler = (rng.uniform(-.57,.57),rng.uniform(-.55,.55),phi)
        result.append((chip,anchor,ids,R,depth+rng.uniform(-.27,.08)*R))
        if len(result)>=29:
            break
    crumbs('Dark chocolate flecks',dark,[(rng.uniform(-58,58),rng.uniform(-51,51),.003,
                                          rng.uniform(.21,.71)) for _ in range(26)])
    return result,[dark,milk]


def update(f):
    with np.load(out/f'{f:04}.npz') as state:
        m = state['mesh']
        v = state['fields'].astype('f')
    surface.vertices.foreach_set('co',(complete_surface(m)*U).ravel())
    for tag,val in zip(CHANNELS,(m[:,3],m[:,4],1.-v[:,2],v[:,3],v[:,8])):
        ring = val[-na:]
        av = val[:na].mean()
        data = np.concatenate((val,np.tile(ring,5),np.array([av,ring.mean()],'f')))
        surface.attributes[tag].data.foreach_set('value',data)
    surface.update()
    if kind==1:
        melt = np.clip((v[:,1].mean()-27.)/24.,0.,1.)
        for mat in chocolate_materials:
            node = mat.node_tree.nodes.get('Principled BSDF')
            node.inputs['Roughness'].default_value = .367-.157*melt
        for chip,anchor,ids,R,depth in chips:
            x,y = m[anchor,:2]
            z = max(.56*R,m[ids,2].mean()+depth+.124*R*melt)
            move(chip,(x,y,z))


def area(name,xyz,target,color,energy,size,height):
    light = bpy.data.lights.new(name,'AREA')
    light.shape = 'RECTANGLE'
    light.color = color
    light.energy = energy
    light.size = size*U
    light.size_y = height*U
    ob = bpy.data.objects.new(name,light)
    s.collection.objects.link(ob)
    move(ob,xyz)
    ob.rotation_euler = (Vector(target)-Vector(xyz)).to_track_quat('-Z','Y').to_euler()


def lighting():
    if not kind:
        area('Oven lamp',(-162,-94,218),(0,0,32),(1.,.708,.45),91.,140,124)
        area('Rear amber strip',(62,162,164),(0,0,54),(1.,.532,.231),88.,215,58)
        area('Door bounce',(134,-218,138),(0,0,38),(.72,.82,1.),52.,210,193)
    else:
        k = 1. if kind==1 else 1.44
        area('Window',(-124*k,81*k,162*k),(0,0,6),(1.,.882,.735),44*k*k,141*k,118*k)
        area('Silk',(117*k,-87*k,90*k),(0,0,8),(.748,.854,1.),18*k*k,134*k,154*k)
        area('Strip',(98*k,126*k,92*k),(0,0,12),(1.,.675,.414),18*k*k,99*k,24*k)


def camera(f):
    time = f/143.
    t = .5-.5*cos(pi*time)
    az = radians((-16.+25*t,22.-23*t,-22.+26*t)[kind])
    angle = radians((28+9*t,34.+12*t,46.+12*t)[kind])
    span = (273.+15.*t,103.+11.*t,186.-6.*t)[kind]
    target = Vector((0.,0.,(28.+14.*t,12.-6.*t,3.3)[kind]))*U
    dist = span*U*cam.data.lens/36.
    direction = Vector((sin(az)*cos(angle),-cos(az)*cos(angle),sin(angle)))
    cam.location = target+dist*direction
    cam.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
    cam.data.dof.focus_distance = dist-(.31,.082,.026)[kind]
    cam.data.dof.aperture_fstop = (1.68,3.84,3.21)[kind]


(oven,tray,skillet)[kind]()
surface = crust()
if kind==1:
    chips,chocolate_materials = chocolate()
lighting()
bpy.ops.object.camera_add()
cam = bpy.context.object
s.camera = cam
cam.data.lens = (60.,64.,68.)[kind]
cam.data.sensor_width = 36.
cam.data.clip_start = .01
cam.data.dof.use_dof = True
cam.data.dof.aperture_blades = 8
settings = dict(scene=scene,frames=list(frames),width=int(width),samples=int(samples),
                engine='Cycles OPTIX',gpu=gpu,seed=seed,blender=bpy.app.version_string,
                source_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest())
(out/f'render_{width}_{samples}_{frames[0]:04}_{frames[-1]:04}.json').write_text(json.dumps(settings,indent=2))
for f in frames:
    update(f)
    camera(f)
    s.render.filepath = str(dest/f'{f:04}.png')
    bpy.ops.render.render(write_still=True)

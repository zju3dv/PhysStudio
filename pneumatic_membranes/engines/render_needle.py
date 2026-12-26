"""Procedural studio, Blender 4.2. Render saved states only."""
import bpy, numpy as np, sys, os, math, json, hashlib
from pathlib import Path
from mathutils import Vector
from math import cos, sin, pi

scene,folder,start,end,width,samples=sys.argv[sys.argv.index('--')+1:]
out=Path(folder)
start,end,width,samples=map(int,(start,end,width,samples))
stills=os.getenv('STILLS','')
frames=list(map(int,stills.split(','))) if stills else list(range(start,end))
assert all(0<=i<144 for i in frames)
(out/'frames').mkdir(exist_ok=True)
state=np.load(out/'states.npz')
X,T=state['x'],state['t']
event=int(state['event'])
cut=state['cut']
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES'
sc.render.resolution_x=sc.render.resolution_y=width
sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG'
sc.render.image_settings.color_mode='RGB'
sc.render.use_persistent_data=True
sc.cycles.samples=samples
sc.cycles.seed=113
sc.cycles.device='GPU'
sc.cycles.max_bounces=5
sc.cycles.diffuse_bounces=2
sc.cycles.glossy_bounces=3
sc.cycles.transparent_max_bounces=12
sc.cycles.use_denoising=True
sc.cycles.denoiser="OPTIX"
sc.render.image_settings.compression=10
sc.cycles.sample_clamp_indirect=4
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.get_devices()
for d in prefs.devices:d.use=d.type=='OPTIX'
assert any(d.use and d.type=='OPTIX' for d in prefs.devices)
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.world=bpy.data.worlds.new('Sky')
sc.world.use_nodes=True
sc.world.node_tree.nodes.get('Background').inputs[0].default_value=(.53,.59,.70,1)
sc.world.node_tree.nodes.get('Background').inputs[1].default_value=.61

def pbr(name,rgb,rough=.37,metal=0.,bump=0.,grain=320.,coat=0.):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nodes=m.node_tree.nodes
    link=m.node_tree.links.new
    bs=nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*rgb,1)
    bs.inputs['Metallic'].default_value=metal
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Coat Weight'].default_value=coat
    bs.inputs['Coat Roughness'].default_value=.18
    if bump:
        tex=nodes.new('ShaderNodeTexCoord')
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=grain
        noise.inputs['Detail'].default_value=2.0
        b=nodes.new('ShaderNodeBump')
        b.inputs['Strength'].default_value=.25
        b.inputs['Distance'].default_value=bump
        link(tex.outputs['Object'],noise.inputs[0])
        link(noise.outputs[0],b.inputs['Height'])
        link(b.outputs[0],bs.inputs['Normal'])
    return m

def mesh(name,p,t,mat,smooth=False):
    data=bpy.data.meshes.new(name)
    data.from_pydata(p,[],t)
    data.update()
    ob=bpy.data.objects.new(name,data)
    sc.collection.objects.link(ob)
    data.materials.append(mat)
    if smooth:data.polygons.foreach_set('use_smooth',np.ones(len(t),dtype=bool))
    return ob

def edge(o,bevel):
    if bevel:
        b=o.modifiers.new('Radiused edges','BEVEL')
        b.width=bevel
        b.segments=4
        b.harden_normals=True
        o.modifiers.new('Milled normals','WEIGHTED_NORMAL')
    return o

def block(x,y,z,w,d,h,mat,b=0.):
    bpy.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
    ob=bpy.context.object
    ob.dimensions=(w,d,h)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    ob.data.materials.append(mat)
    return edge(ob,b)

def cyl(p,r,h,mat,b=.0,axis='z',n=96):
    bpy.ops.mesh.primitive_cylinder_add(vertices=n,radius=r,depth=h,location=p)
    ob=bpy.context.object
    if axis=='x':ob.rotation_euler[1]=pi/2
    ob.data.materials.append(mat)
    for face in ob.data.polygons:face.use_smooth=len(face.vertices)==4
    return edge(ob,b)

def orb(p,r,mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=112,ring_count=64,radius=r,location=p)
    ob=bpy.context.object
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob

def turn(x,y,profile,material):
    n=144
    p=[(x+r*cos(i*2*pi/n),y+r*sin(i*2*pi/n),z) for r,z in profile for i in range(n)]
    t=[]
    for k in range(len(profile)):
        a=k*n
        b=(k+1)%len(profile)*n
        for i in range(n):
            j=(i+1)%n
            t.append((a+i,a+j,b+j,b+i))
    ob=mesh('Turning',p,t,material)
    for face in ob.data.polygons:face.use_smooth=abs(face.normal.z)<.01
    return ob

def ring(x,y,z,r0,r1,h,mat,b=.002):
    return turn(x,y,[(r0,z),(r1-b,z),(r1,z+b),(r1,z+h-b),(r1-b,z+h),(r0+b,z+h),(r0,z+h-b)],mat)


assert scene=='balloon'
mat=pbr('Vermilion latex',(.704,.018,.036),.32,.015,.00057,272.,.27)
# A soft rolled neck and a flush, hidden supply. The rest of the cap is simulated.
ring(0.,0.,.002,.054,.089,.028,mat,.012)
cyl((0.,0.,.011),.062,.021,mat,.006)

# Turned sewing pin in a linear slide, local +Z aligned to the recorded shaft.
needle=bpy.data.objects.new('Pin assembly',None)
sc.collection.objects.link(needle)
needle.rotation_euler=Vector(state['axis']).to_track_quat('Z','Y').to_euler()
if bool(state['enabled']):
    steel=pbr('Tempered steel',(.112,.136,.18),.18,.93,.00008,358.)
    chrome=pbr('Burnished tip',(.265,.321,.391),.158,.98)
    bronze=pbr('Ferrule',(.67,.312,.064),.22,.86,.00031,367.)
    slate=pbr('Blackened collet',(.014,.021,.034),.318,.63,.00015,443.)
    head=pbr('Blue glass enamel',(.008,.108,.55),.198,.085,.0004,307.,.52)
    # The long taper terminates at the exact saved contact coordinate.
    bpy.ops.mesh.primitive_cone_add(vertices=96,radius1=.0007,radius2=.019,
                                   depth=.225,location=(0.,0.,.1125))
    tip=bpy.context.object
    tip.data.materials.append(chrome)
    for f in tip.data.polygons:f.use_smooth=len(f.vertices)==4
    tip.parent=needle
    cyl((0.,0.,.591),.019,.734,steel,.0004).parent=needle
    cyl((0.,0.,.894),.024,.048,bronze,.002).parent=needle
    orb((0.,0.,.994),.108,head).parent=needle
    for z,r,h,m in [(1.107,.067,.054,bronze),(1.175,.078,.102,slate),
                    (1.248,.062,.065,chrome),(2.62,.044,2.72,steel)]:
        cyl((0.,0.,z),r,h,m,.003).parent=needle
    for i in range(4):
        cyl((0.,0.,1.144+.021*i),.079,.005,steel,.001).parent=needle

# A continuous curved sweep keeps the background free of a visible horizon.
profile=[(-15.,0.),(2.7,0.)]
profile.extend((2.7+2.*sin(a),2.-2.*cos(a)) for a in np.linspace(0.,pi/2,49)[1:])
profile.append((4.7,13.))
verts=[(x,y,z) for y,z in profile for x in [-18.,18.]]
faces=[(i,i+1,i+3,i+2) for i in range(0,len(verts)-2,2)]
mesh('Paper sweep',verts,faces,pbr('Warm grey',(.438,.464,.49),.74,.0,.00029,112.),True)

def light(location,target,w,h,power,rgb,angle=0.):
    d=bpy.data.lights.new('Softbox','AREA')
    d.energy=power
    d.shape='RECTANGLE'
    d.size=w
    d.size_y=h
    d.color=rgb
    o=bpy.data.objects.new('Softbox',d)
    sc.collection.objects.link(o)
    o.location=location
    o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    o.rotation_euler.rotate_axis('Z',angle)

light((-2.61,-2.67,4.7),(0,0,1.),2.42,1.33,276.,(1.,.901,.782),.28)
light((3.16,.43,2.75),(0,0,1.),.37,2.71,131.,(.725,.869,1.),.13)
light((-.83,1.97,3.69),(0,0,1.),3.47,.45,172.,(.95,.975,1.),.19)
light((-2.87,.75,1.43),(0,0,.89),.28,2.61,54.,(.791,.921,1.))
light((.05,1.43,3.02),(0,4.6,2.32),5.,3.,289.,(1.,.967,.908))
camera=bpy.data.cameras.new('Product')
cam=bpy.data.objects.new('Product',camera)
sc.collection.objects.link(cam)
sc.camera=cam

camera.lens=72.
def ease(t):
    a=np.clip(t,0.,1.)
    return a*a*(3.-2.*a)
def view(i):
    t=i/143.
    grow=ease(i/55.)
    approach=ease((i-45)/42.)
    recoil=ease((i-event-4)/35.) if event>=0 else 0.
    az=-.219+.46*ease(t)
    el=.196-.053*approach+.529*recoil
    span=2.31+.677*grow+.704*approach-1.067*recoil
    target=(.449*approach-.534*recoil,0.,.656+.376*grow-.783*recoil)
    center=Vector(target)
    cam.location=center+Vector((cos(el)*sin(az),-cos(el)*cos(az),sin(el)))*(span*camera.lens/36.)
    cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()

surface=None
prev=-1
for i in frames:
    if event>=0 and i>=event:
        age=(state['time'][i]-state['time'][event]) if 'time' in state else (i-event)/24.
        mask=cut>age
    else:mask=cut>=0.
    total=int(mask.sum())
    if total!=prev:
        if surface:
            old=surface.data
            bpy.data.objects.remove(surface,do_unlink=True)
            bpy.data.meshes.remove(old)
        surface=mesh('Elastic membrane',X[i].tolist(),T[mask].tolist(),mat,True)
        if scene=='balloon':
            mod=surface.modifiers.new('Latex gauge','SOLIDIFY')
            mod.thickness=.0056
            mod.offset=-1.
        prev=total
    else:
        surface.data.vertices.foreach_set('co',X[i].ravel())
        surface.data.update()
    needle.location=state['tip'][i]
    view(i)
    sc.render.filepath=str(out/f'frames/{i:04d}.png')
    bpy.ops.render.render(write_still=True)
(out/f'render_{frames[0]:04d}_{frames[-1]:04d}.json').write_text(json.dumps(dict(
    scene=scene,indices=frames,width=width,samples=samples,backend='Cycles OptiX',
    blender=bpy.app.version_string,seed=113,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))

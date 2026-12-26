"""Cycles product shots from archived states. Geometry dimensions in millimeters."""
import os
import sys
import json
import hashlib
import math
from math import pi, sin, cos
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

S = .01
X = (0,pi/2,0)
Y = (pi/2,0,0)
SEED = 1441
rng = np.random.default_rng(SEED)

def xyz(p):
    return Vector(p)*S

def node(name,p=(0,0,0),parent=None,rot=(0,0,0),data=None):
    obj=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.parent=parent
    obj.location=xyz(p)
    obj.rotation_euler=rot
    if data is None:
        obj.empty_display_size=.02
    return obj

def mat(name,c,rough=.3,metal=0.,coat=0.,trans=0.,grain=None):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    tree=m.node_tree
    bs=tree.nodes.get("Principled BSDF")
    for key,value in [('Base Color',(*c,1)),('Roughness',rough),('Metallic',metal),
                      ('Coat Weight',coat),('Coat Roughness',.14),('Transmission Weight',trans)]:
        bs.inputs[key].default_value=value
    if grain:
        scale,strength,depth=grain
        noise=tree.nodes.new("ShaderNodeTexNoise")
        tex=tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(tex.outputs['Object'],noise.inputs['Vector'])
        noise.inputs['Scale'].default_value=100/scale
        noise.inputs['Detail'].default_value=2.
        bump=tree.nodes.new("ShaderNodeBump")
        bump.inputs['Strength'].default_value=strength
        bump.inputs['Distance'].default_value=depth*S
        tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    return m

def mesh(name,verts,faces,m,p,parent,rot,bevel=0,smooth=False):
    data=bpy.data.meshes.new(name)
    data.from_pydata((np.asarray(verts)*S).tolist(),[],faces)
    data.update()
    o=node(name,p,parent,rot,data)
    data.materials.append(m)
    if smooth:
        for f in data.polygons:
            f.use_smooth=True
    if bevel:
        mod=o.modifiers.new("Edge break","BEVEL")
        mod.width=bevel*S
        mod.segments=4
        mod.harden_normals=True
        o.modifiers.new("Face normals","WEIGHTED_NORMAL")
    return o

def solid(name,outline,h,m,p,parent,rot,b):
    n=len(outline)
    vs=[(x,y,z) for z in (-h/2,h/2) for x,y in outline]
    fs=[list(reversed(range(n))),list(range(n,n*2))]
    fs.extend((j,(j+1)%n,(j+1)%n+n,j+n) for j in range(n))
    return mesh(name,vs,fs,m,p,parent,rot,b)

def box(p,d,m,b=0,parent=None,rot=(0,0,0),radius=0):
    a,w,h=np.array(d)*.5
    corners=[(1,1),(-1,1),(-1,-1),(1,-1)]
    outline=[(x*a,y*w) for x,y in corners]
    if radius:
        outline=[]
        for j,(x,y) in enumerate(corners):
            for phi in np.linspace(j*pi/2,(j+1)*pi/2,17):
                outline.append(((a-radius)*x+radius*cos(phi),(w-radius)*y+radius*sin(phi)))
    return solid("Housing",outline,2*h,m,p,parent,rot,b)

def cyl(p,r,h,m,parent=None,rot=(0,0,0),b=0,n=64):
    outline=[(r*cos(2*pi*i/n),r*sin(2*pi*i/n)) for i in range(n)]
    o=solid("Turned",outline,h,m,p,parent,rot,b)
    if n>12:
        for f in list(o.data.polygons)[2:]:
            f.use_smooth=True
    return o

def line(points,r,m,parent=None,soft=False):
    data=bpy.data.curves.new('Bent tube','CURVE')
    data.dimensions='3D'
    data.resolution_u=10
    data.bevel_depth=r*S
    data.bevel_resolution=4
    data.use_fill_caps=True
    path=data.splines.new('BEZIER' if soft else 'POLY')
    if soft:
        path.bezier_points.add(len(points)-1)
        for v,p in zip(path.bezier_points,points):
            v.co=xyz(p)
            v.handle_left_type='AUTO'
            v.handle_right_type='AUTO'
    else:
        path.points.add(len(points)-1)
        for v,p in zip(path.points,points):
            v.co=(*xyz(p),1)
    data.materials.append(m)
    return node('Tube',parent=parent,data=data)

def spun(name,p,profile,m,parent=None,rot=(0,0,0),n=96):
    pts=[(r*cos(i*2*pi/n),r*sin(i*2*pi/n),z) for r,z in profile for i in range(n)]
    faces=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
           for j in range(len(profile)-1) for i in range(n)]
    return mesh(name,pts,faces,m,p,parent,rot,smooth=True)

def lamp(p,target,watts,w,h,color):
    data=bpy.data.lights.new("Softbox",'AREA')
    data.shape='RECTANGLE'
    data.size=w*S
    data.size_y=h*S
    data.energy=watts
    data.color=color
    o=node("Softbox",p,data=data)
    o.rotation_euler=(xyz(target)-o.location).to_track_quat('-Z','Y').to_euler()

def smooth(t,a,b):
    f=max(0,min(1,(t-a)/(b-a)))
    return f*f*(3-2*f)

def view(look,az,el,span,fstop=6.3):
    direction=Vector((sin(az)*cos(el),-cos(az)*cos(el),sin(el)))
    length=span*cam.data.lens/36.
    cam.location=xyz(look)+direction*length*S
    cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
    cam.data.dof.focus_distance=length*S
    cam.data.dof.aperture_fstop=fstop

def setup(width,samples):
    global cam,steel,dark,black,navy,brass,orange,blue,verm
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine='CYCLES'
    pref=bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type='OPTIX'
    pref.get_devices()
    for d in pref.devices:
        d.use=(d.type=='OPTIX')
    devices=[d.name for d in pref.devices if d.use and d.type=='OPTIX']
    if not devices:
        raise RuntimeError("An OptiX GPU is required.")
    c=scene.cycles
    c.device='GPU'
    c.samples=samples
    c.seed=SEED
    c.use_denoising=True
    c.denoiser='OPTIX'
    c.max_bounces=5
    c.diffuse_bounces=2
    c.glossy_bounces=4
    c.transmission_bounces=6
    c.caustics_reflective=False
    c.caustics_refractive=False
    c.sample_clamp_indirect=5
    c.adaptive_threshold=.03
    scene.render.use_persistent_data=True
    scene.render.resolution_x=scene.render.resolution_y=width
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.compression=18
    scene.render.fps=24
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    scene.view_settings.exposure=-.235
    c.use_animated_seed=False
    scene.world=bpy.data.worlds.new("Studio")
    scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value=(.41,.51,.63,1.)
    bg.inputs['Strength'].default_value=.46
    cam=node('Camera',data=bpy.data.cameras.new("Close focus"))
    scene.camera=cam
    cam.data.lens=59
    cam.data.sensor_width=36
    cam.data.dof.use_dof=True
    steel=mat('Polished alloy',(.5,.57,.64),.265,.89,grain=(.68,.04,.002))
    dark=mat('Graphite',(.052,.067,.091),.26,.76)
    black=mat('Black elastomer',(.011,.014,.019),.38)
    navy=mat('Powder coat',(.026,.056,.088),.3,.28,grain=(.96,.1,.032))
    brass=mat('Brass',(.59,.348,.105),.236,.84)
    orange=mat('Safety orange',(.955,.235,.018),.257,.24,.3)
    blue=mat('Cerulean',(.016,.241,.54),.247,.32,.12)
    verm=mat('Vermilion',(.771,.072,.012),.348,grain=(.57,.11,.006))
    return scene,devices

from mathutils import Matrix
sys.path.insert(0,str(Path(__file__).resolve().parent))
from puzzle import HOME,NORMAL,NAMES,rotate
from sharpa import Wave,stl

def place(obj,p,R):
    obj.location=xyz(p)
    obj.rotation_mode='QUATERNION'
    obj.rotation_quaternion=Matrix(R.tolist()).to_quaternion()

def bearing_frame(n):
    u=np.array([1,0,0]) if n[0]==0 else np.array([0,1,0])
    return np.column_stack((u,np.cross(n,u),n))

def mount(name,root,n,p):
    o=node(name,parent=root)
    place(o,p,bearing_frame(n))
    return o

def puzzle(root,state):
    # Black, softly rounded, fully modeled cubies. Face caps travel with the solids.
    colors=[(.77,.009,.019),(.995,.18,.004),(.005,.085,.73),(.006,.59,.119),
            (.93,.97,1.),(1.,.77,.005)]
    pieces=[]
    polymer=mat('ABS',(.006,.008,.011),.235,.04,.21,grain=(.32,.08,.003))
    caps=[mat('Polycarbonate '+n,col,.255,.015,.29,grain=(.29,.095,.005)) for n,col in zip(NAMES,colors)]
    for i,c in enumerate(HOME):
        cube=box((0,0,0),(20.4,20.4,20.4),polymer,1.28,root)
        pieces.append(cube)
        for j,n in enumerate(NORMAL):
            if c@n!=1:continue
            face=mount('Tile',cube,n,n*10.22)
            box((0,0,0),(18.63,18.63,.56),caps[j],.14,face,radius=1.81)
    cyl((0,0,0),9.8,19.4,black,root,b=1.)
    def update(i):
        for o,p,R in zip(pieces,state['p'][i],state['Q'][i]): place(o,1000*p,R)
    return update

def bolt(p,r,parent,rot=(0,0,0)):
    a=node('Socket screw',p,parent,rot)
    cyl((0,0,0),r,.64*r,steel,a,b=.09*r,n=24)
    cyl((0,0,.32*r),.51*r,.04*r,black,a,n=6)

def wave_hand(root,state,side):
    h=Wave(side)
    parts=[node(name,parent=root) for _,_,_,_,name in h.joints]
    shell=mat('Ceramic pearl',(.67,.739,.85),.27,.22,.21,grain=(.29,.08,.004))
    joint=mat('Dark titanium',(.122,.161,.203),.31,.74)
    grip=mat('Tactile elastomer',(.031,.61,.279),.47,grain=(.4,.26,.023))
    cache={}
    for i,M,path,rubber in h.vis:
        if path not in cache:
            # Binary STL in meters, vertex weld and crease-respecting smooth shading.
            v,inds=np.unique(stl(path),axis=0,return_inverse=True)
            data=bpy.data.meshes.new(path.stem)
            data.from_pydata((v*1000*S).tolist(),[],inds.reshape(-1,3).tolist())
            data.update()
            for f in data.polygons: f.use_smooth=True
            material=grip if rubber else (joint if '_VL' in path.stem else shell)
            data.materials.append(material)
            cache[path]=data
        o=node(path.stem,parent=parts[i],data=cache[path])
        place(o,1000*M[:3,3],M[:3,:3])
        split=o.modifiers.new('Machined edges','EDGE_SPLIT')
        split.use_edge_angle=True
        split.split_angle=.65
    # Passive modular tool flange, attached at wrist_site.
    for z,r,length,material in [(-4,26,9,joint),(-10,25.4,4,steel),(-14,24.8,4,navy),
                                (-18,25,4,blue),(-22,25,4,steel),(-62,23,76,navy)]:
        cyl((0,0,z),r,length,material,parts[0],b=.65)
    for k in range(6):
        a=k*pi/3.
        bolt((20*cos(a),20*sin(a),.69),1.6,parts[0])
    def update(i):
        poses=state[side][i] if side=='right' else state[side]
        for part,M in zip(parts,poses):
            place(part,M[:3,3]*1000,M[:3,:3])
    return update

def seat(root):
    # Fixed L-seat. Every shoulder is below the moving layers' swept volumes.
    for n in NORMAL[[1,5]]:
        t=np.array([-1,0,0]) if n[2]!=0 else np.array([0,0,-1])
        part=mount('Passive seat',root,n,31.5*n+12*t)
        dims=(33,46) if n[2]!=0 else (46,33)
        box((0,0,1.35),(*dims,2.7),black,.55,part,radius=3.)
        box((0,0,4.2),(*dims,3),blue,.66,part,radius=3.)
        box((0,0,9.7),(*dims,8),navy,1.5,part,radius=3.)
    box((-36,0,-36),(14,45,14),navy,1.6,root)
    # Both leg mounts meet the center post on the tilted fixture.
    cyl((-8,0,-101),14,101,navy,b=1.5)
    for z,r,d,m in [(-62,18,10,dark),(-68,17,3,steel),(-73,15.7,3,blue),(-132,16,9,steel),
                    (-140,21,9,dark),(-151,48,15,navy),(-160,46,4,black)]:
        cyl((-8,0,z),r,d,m,b=1.)
    for k in range(6):
        a=k*pi/3.
        bolt((-8+37*cos(a),37*sin(a),-142.9),2.7,None)

def chuck(parent):
    # Coaxial linear slide and four-pad rotary head.
    # Free-spinning centering plungers retain the cube during stroke exchanges.
    cyl((0,0,32.5),3.35,2.,black,parent,b=.31,n=32)
    cyl((0,0,34.15),3.6,1.3,steel,parent,b=.18,n=32)
    cyl((0,0,48.),2.05,27.,steel,parent,b=.17,n=32)
    head=node('Cross head',parent=parent)
    for k in range(4):
        spoke=node('Finger',parent=head,rot=(0,0,k*pi/2))
        cyl((21,0,1.8),4.45,3.6,black,spoke,b=.6,n=32)
        cyl((21,0,5.2),4.2,3.4,steel,spoke,b=.45,n=32)
        box((12.1,0,8.4),(24.2,7.6,4.8),orange,.86,spoke,radius=2.4)
        bolt((20.9,0,11.),1.6,spoke)
        box((14,0,11.),(6,2.9,.6),navy,.27,spoke,radius=.6)
    cyl((0,0,9),9.7,8,navy,head,b=.85)
    cyl((0,0,13.3),8.7,1.7,steel,head,b=.36)
    cyl((0,0,32),6.5,36,steel,head,b=.4)
    for z,r,l,m in [(74,10,4,dark),(77,12,3,steel),(81,13,6,blue),(89,16,10,dark),
                    (95,16,2,steel),(100,16,8,navy),(130,17,52,navy),(159,18,6,steel)]:
        cyl((0,0,z),r,l,m,parent,b=.6)
    for k in range(12):
        fin=node('Heat sink',parent=parent,rot=(0,0,k*pi/6))
        box((17,0,128),(2.4,3,44),dark,.65,fin)
    for k in [-1,1]:
        for j in [-1,1]:
            bolt((k*13,j*13,102),1.91,parent,(pi,0,0))
    box((0,0,105),(34,34,6),steel,1.1,parent,radius=3)
    box((0,0,169),(42,42,16),navy,1.6,parent,radius=4)
    return head

def machine(root,state):
    heads=[chuck(mount(name,root,n,np.zeros(3))) for name,n in zip(NAMES,NORMAL)]
    for s in [-1,1]:
        for t in [-1,1]:
            for k in range(3):
                d=np.roll([338,14,14],k)
                p=np.roll([0,s*169,t*169],k)
                box(p,d,dark,1.2,root)
                box(p,np.roll([335,14.5,4],k),steel,.55,root)
    for i,n in enumerate(NORMAL):
        branch=mount('Bearing carrier',root,n,169*n)
        box((0,0,0),(335,15,16),navy,1.5,branch)
    def update(i):
        for head,(alpha,gap) in zip(heads,state['robot'][i]):
            head.location.z=(31.5+1000*gap)*S
            head.rotation_euler.z=float(alpha)
    return update

def studio(name):
    # Large, softly lit, uninterrupted ESD surface.
    table=[(.08,.139,.19),(.068,.092,.128),(.025,.05,.08)][('solo','duo','robot').index(name)]
    floor=-162 if name=='solo' else -310 if name=='duo' else -177
    tablemat=mat('Fine rubber',table,.61,grain=(1.7,.13,.05))
    box((0,0,floor-12),(4800,4400,24),tablemat,3.)
    edge=mat('Screen printed rulings',tuple(v*1.52 for v in table),.59)
    for x in range(-440,460,40):
        box((x,0,floor),( .22,1200,.022),edge)
        box((0,x,floor),(1200,.22,.022),edge)
    for x in range(-30,30):
        box((300+x*90,790,280),(84,80,1480),navy,10.)
    lamp((-180,-170,341),(0,0,0),245,278,188,(1.,.906,.791))
    lamp((270,-95,177),(0,0,0),112,110,293,(.745,.861,1.))
    lamp((-225,132,188),(0,0,0),150,224,75,(.663,.835,1.))
    lamp((0,-291,21),(0,0,0),62,337,99,(1.,.988,.94))

def main():
    name,output,start,end,width,samples=sys.argv[sys.argv.index('--')+1:]
    out=Path(output).resolve()
    frames=out/'frames'
    frames.mkdir(exist_ok=True)
    stills=os.environ.get("STILLS","").strip()
    indices=[int(i) for i in stills.split(',') if i.strip()] if stills else list(range(int(start),int(end)))
    assert indices and min(indices)>=0 and max(indices)<144
    with np.load(out/'state.npz',allow_pickle=False) as archive:
        state={k:archive[k] for k in archive.files if k!='trace'}
    assert state['p'].shape==(144,26,3) and np.isfinite(state['p']).all()
    scene,devices=setup(int(width),int(samples))
    scene.render.image_settings.compression=10
    cam.data.lens=65.
    scene.cycles.use_adaptive_sampling=False
    studio(name)
    root=node('Fixture coordinates')
    updates=[puzzle(root,state)]
    if name=='robot': updates.append(machine(root,state))
    else:
        updates.append(wave_hand(root,state,'right'))
        if name=='solo':
            root.rotation_euler.y=-.62
            seat(root)
        else:
            updates.append(wave_hand(root,state,'left'))
            root.rotation_euler.y=-.235
    settings=dict(scene=name,blender=bpy.app.version_string,engine="Cycles OptiX",devices=devices,
                  seed=SEED,width=int(width),samples=int(samples),indices=indices,
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/f"render_{indices[0]:04d}_{indices[-1]:04d}_{width}.json").write_text(json.dumps(settings,indent=2))
    for i in indices:
        for update in updates: update(i)
        u=i/143.
        blend=smooth(u,0,1)
        if name=='solo':
            view((0,0,21.),.255-.278*blend,.475+.143*sin(.72*pi*u),207-27*sin(pi*u),6.6)
        elif name=='duo':
            view((-5,0,0),.20+.51*blend,.34+.17*sin(pi*u),240-34*sin(pi*u),7.2)
        else:
            view((0,0,0),.44+.22*blend,.47+.105*sin(pi*u),191-43*sin(pi*u),7.8)
        bpy.context.view_layer.update()
        scene.render.filepath=str(frames/f"{i:04d}.png")
        bpy.ops.render.render(write_still=True)

if __name__=='__main__': main()

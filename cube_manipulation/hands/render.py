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
    A=state[side]
    assert A.shape==(144,23,4,4)
    assert np.array_equal(A[:,0],np.broadcast_to(A[0,0],A[:,0].shape))
    anchor(root,A[0,0],side)
    def update(i):
        poses=A[i]
        for part,M in zip(parts,poses):
            place(part,M[:3,3]*1000,M[:3,:3])
    return update

TILT=-pi/4
FLOOR=-134.
def socket(center,r,z,parent=None):
    for i in range(6):
        a=(i+.5)*pi/3
        bolt((center[0]+r*cos(a),center[1]+r*sin(a),z),2.5,parent)

def foundation(x,y,rtop):
    height=rtop-FLOOR
    assert height>24.
    for dz,r,h,m in [(2,41,4,black),(8,43,10,dark),(14,41.5,2,steel),(18,25,6,navy)]:
        cyl((x,y,FLOOR+dz),r,h,m,b=.75)
    socket((x,y),34.5,FLOOR+15.8)
    up=height-20.
    cyl((x,y,FLOOR+20+up/2),17,up,navy,b=.8)
    for dz,r,h,m in [(23,19,6,dark),(27,18,.9,steel),(height-11,18,1.8,blue),(height-5,19,9,dark)]:
        cyl((x,y,FLOOR+dz),r,h,m,b=.38)

def seat(root):
    # The two perpendicular jaws constrain the lower corner only. The top
    # and right layer sweeps both clear the lips by at least 5 mm.
    for n in NORMAL[[1,5]]:
        t=np.array([-1,0,0]) if n[2]!=0 else np.array([0,0,-1])
        jaw=mount('Fixed jaw',root,n,31.5*n+12*t)
        w,d=(33,46) if n[2]!=0 else (46,33)
        for z,h,m,b in [(1.18,2.36,black,.34),(3.45,2.18,steel,.42),(5.,.95,blue,.19),(9.97,9,navy,1.1)]:
            box((0,0,z),(w,d,h),m,b,jaw,radius=2.4)
        for j in (-1.,1.):
            bolt((j*(w/2-5),0,14.52),1.83,jaw)
    box((-37.5,0,-37.5),(17,44,17),navy,1.75,root)
    # A small rear stop keeps the indexed body against the angle block.
    box((-16,32.75,-16),(18,2.5,18),black,.6,root)
    box((-23,36,-23),(32,4,32),navy,1.,root,radius=3)
    box((-38,28,-38),(12,19,12),navy,1.,root)
    foundation(0,0,-58.)
    box((0,0,-59),(29,43,13),dark,2.,radius=3)
    for x in [-7,7]:
        bolt((x,-21.9,-59),2.2,None,Y)

def anchor(root,wrist,side):
    # The hand's local wrist frame is the mounting datum. Its parent and
    # every single rigid fastener remain stationary throughout the take.
    plate=node('Fixed '+side+' tool flange',parent=root)
    place(plate,wrist[:3,3]*1000,wrist[:3,:3])
    for z,r,h,m in [(-4,25,10,dark),(-10,25.8,3,steel),(-13,25,3,blue),
                    (-16,25.5,3,navy),(-19,25.5,3,steel),(-26,24,11,dark),
                    (-33,22,5,black),(-37,23,4,steel)]:
        cyl((0,0,z),r,h,m,plate,b=.52)
    for i in range(8):
        a=(i+.5)*pi/4
        bolt((21.5*cos(a),21.5*sin(a),-20.9),1.85,plate,(pi,0,0))
    box((0,0,-49),(54,54,24),navy,2.2,plate,radius=5.)
    for i in (-1,1):
        for j in (-1,1):
            bolt((i*20,j*20,-61.1),2.44,plate,(pi,0,0))
    p=rotate([0,1,0],TILT)@(wrist[:3,3]*1000-51*wrist[:3,2])
    x,y,z=p
    # Clamped crosshead with an instrument post bolted to the breadboard.
    foundation(x,y,z-15.)
    cyl((x,y,z-13),17,14,steel,b=.5)
    box((x,y,z-22),(40,39,14),dark,1.8,radius=4)
    bolt((x,y-20,z-22),2.8,None,Y)
    for k in [-1,1]:
        cyl((x+k*11,y+16,z-22),4.8,11,black,rot=Y,b=.45)
        line([(x+k*11,y+21,z-22),(x+k*12,y+47,z-25),
              (x+k*14,y+60,z*.52-12),(x+k*16,y+47,FLOOR+14),
              (x+k*28,y+104,FLOOR+4),(x+k*30,y+420,FLOOR+4)],2.6,black,soft=True)

def studio(name):
    tablemat=mat('Anodized plate',(.071,.086,.103),.49,.38,grain=(.88,.15,.014))
    box((0,0,FLOOR-14),(3900,2400,28),tablemat,3.)
    for x in range(-297,304,50):
        for y in range(-202,465,50):
            cyl((x,y,FLOOR+.02),3.65,.05,dark,n=24)
            cyl((x,y,FLOOR+.06),2.83,.05,black,n=24)
    for x in range(-22,23):
        box((x*86,655,140),(84,80,1480),navy,7.)
    lamp((-182,-180,329),(0,10,18),210,270,188,(1.,.927,.833))
    lamp((290,-85,193),(0,0,18),115,140,252,(.755,.881,1.))
    lamp((-228,155,192),(0,40,26),181,194,68,(.629,.812,1.))
    lamp((0,-290,15),(0,0,0),52,337,99,(1.,.988,.94))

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
    assert name in ('solo','duo')
    root.rotation_euler.y=TILT
    seat(root)
    updates.append(wave_hand(root,state,'right'))
    if name=='duo': updates.append(wave_hand(root,state,'left'))
    settings=dict(scene=name,blender=bpy.app.version_string,engine="Cycles OptiX",devices=devices,
                  seed=SEED,width=int(width),samples=int(samples),indices=indices,
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/f"render_{indices[0]:04d}_{indices[-1]:04d}_{width}.json").write_text(json.dumps(settings,indent=2))
    for i in indices:
        for update in updates: update(i)
        # Two locked cameras. Cut during the neutral interval between strokes.
        if name=='solo':
            if i<35: view((0,54,23.),.56,.54,277.,11.)
            else: view((0,6,17.),-.045,.595,163.,11.)
        else:
            if i<29: view((0,52.,24.),-.27,.49,288.,12.)
            else: view((0,5.,18.),.025,.595,176.,11.)
        bpy.context.view_layer.update()
        scene.render.filepath=str(frames/f"{i:04d}.png")
        bpy.ops.render.render(write_still=True)

if __name__=='__main__': main()

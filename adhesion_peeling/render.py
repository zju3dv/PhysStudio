"""Cycles studio for cached sheet states. Geometry dimensions in mm."""
import os, sys, json, hashlib
from pathlib import Path
from math import sin,cos,pi,atan2,radians
import numpy as np
import bpy
from mathutils import Vector

scene,root,lo,hi,width,spp=sys.argv[sys.argv.index('--')+1:]
out=Path(root)
cache=np.load(out/'states.npz')
frames=out/'frames'
frames.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES'
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.refresh_devices()
for device in prefs.devices:
    device.use=device.type=='OPTIX'
assert any(device.use and device.type=='OPTIX' for device in prefs.devices)
sc.cycles.device='GPU'
sc.cycles.samples=int(spp)
sc.cycles.use_denoising=True
sc.cycles.denoiser='OPTIX'
sc.cycles.max_bounces=5
sc.cycles.diffuse_bounces=2
sc.cycles.glossy_bounces=3
sc.cycles.transparent_max_bounces=8
sc.cycles.use_adaptive_sampling=True
sc.cycles.adaptive_threshold=.044
sc.render.use_persistent_data=True
sc.render.resolution_x=sc.render.resolution_y=int(width)
sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG'
sc.render.image_settings.color_mode='RGB'
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.world=bpy.data.worlds.new('Studio')
sc.world.use_nodes=True
sc.world.node_tree.nodes.get('Background').inputs['Color'].default_value=(.26,.30,.38,1)
camdata=bpy.data.cameras.new('Macro')
camdata.clip_end=18000
cam=bpy.data.objects.new('Macro',camdata)
sc.collection.objects.link(cam)
sc.camera=cam

def aim(o,p):
    o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
def panel(p,wh,power,color,target=(0,0,0)):
    l=bpy.data.lights.new('Silk','AREA')
    l.energy=power
    l.shape='RECTANGLE'
    l.size,l.size_y=wh
    l.color=color
    obj=bpy.data.objects.new('Silk',l)
    sc.collection.objects.link(obj)
    obj.location=p
    aim(obj,target)
panel((-186,-135,287),(270,190),1750000,(1.,.90,.79))
panel((157,98,190),(44,295),1120000,(.78,.89,1.))
panel((-123,151,102),(22,215),530000,(1.,.87,.69))
panel((236,-219,88),(114,232),550000,(.92,.96,1.))

def mat(name,col,r=.32,metal=0,grain=0,alpha=1.,coat=0.):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nt=m.node_tree
    n=nt.nodes.new
    link=nt.links.new
    s=nt.nodes.get('Principled BSDF')
    s.inputs['Base Color'].default_value=(*col,1)
    s.inputs['Roughness'].default_value=r
    s.inputs['Metallic'].default_value=metal
    s.inputs['Alpha'].default_value=alpha
    s.inputs['Coat Weight'].default_value=coat
    if grain:
        coord=n('ShaderNodeTexCoord')
        noise=n('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=3.9
        noise.inputs['Detail'].default_value=3.4
        link(coord.outputs['Object'],noise.inputs['Vector'])
        bump=n('ShaderNodeBump')
        bump.inputs['Strength'].default_value=grain
        bump.inputs['Distance'].default_value=.047
        link(noise.outputs[0],bump.inputs['Height'])
        link(bump.outputs['Normal'],s.inputs['Normal'])
        ramp=n('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position=.21
        ramp.color_ramp.elements[1].position=.79
        for e,k in zip(ramp.color_ramp.elements,[1-grain*.65,1+grain*.65]):
            e.color=(*[i*k for i in col],1)
        link(noise.outputs[0],ramp.inputs[0])
        link(ramp.outputs[0],s.inputs['Base Color'])
    return m

def art(m,rgb,emit=0.):
    # Pack planar ink fields into a linear floating point texture.
    h,w=rgb.shape[:2]
    img=bpy.data.images.new('Artwork',width=w,height=h,float_buffer=True,alpha=True)
    img.colorspace_settings.name='Non-Color'
    buf=np.ones((h,w,4),'f')
    buf[:,:,:3]=np.clip(rgb,0,2)
    img.pixels.foreach_set(buf.ravel())
    img.update()
    tex=m.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image=img
    tex.extension='EXTEND'
    s=m.node_tree.nodes.get('Principled BSDF')
    m.node_tree.links.new(tex.outputs[0],s.inputs['Base Color'])
    if emit:
        m.node_tree.links.new(tex.outputs[0],s.inputs['Emission Color'])
        s.inputs['Emission Strength'].default_value=emit

def finish(o,m,bevel=0,smooth=False,parent=None):
    if m:o.data.materials.append(m)
    if smooth:
        for f in o.data.polygons:f.use_smooth=True
    if bevel:
        mod=o.modifiers.new('Rolled edge','BEVEL')
        mod.width=bevel
        mod.segments=4
        mod.harden_normals=True
        o.modifiers.new('Normals','WEIGHTED_NORMAL')
    if parent:o.parent=parent
    return o
def empty():
    o=bpy.data.objects.new('Assembly',None)
    sc.collection.objects.link(o)
    return o
Y=(pi/2,0,0)
Z=(0,0,0)
def cyl(p,r,h,m,bevel=.16,rot=Z,parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=96,radius=r,depth=h,location=p,rotation=rot)
    return finish(bpy.context.object,m,bevel,True,parent)
def solid(p,d,m,b=.12,parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1,location=p)
    o=bpy.context.object
    o.dimensions=d
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    return finish(o,m,b,False,parent)
def mesh(name,points,faces,m,uv=None,parent=None):
    me=bpy.data.meshes.new(name)
    me.from_pydata(points,[],faces)
    me.update()
    o=bpy.data.objects.new(name,me)
    sc.collection.objects.link(o)
    if uv is not None:
        layer=me.uv_layers.new()
        for l in me.loops:layer.data[l.index].uv=uv[l.vertex_index]
    return finish(o,m,0,True,parent)
def lathe(profile,m,parent=None,rot=Z):
    sides=160
    pts=[(r*cos(2*pi*i/sides),r*sin(2*pi*i/sides),z) for r,z in profile for i in range(sides)]
    faces=[(j*sides+i,j*sides+(i+1)%sides,(j+1)*sides+(i+1)%sides,(j+1)*sides+i) for j in range(len(profile)-1) for i in range(sides)]
    o=mesh('Turned',pts,faces,m,parent=parent)
    o.rotation_euler=rot
    return o
def thread(points,r,m,parent=None):
    data=bpy.data.curves.new('Piping','CURVE')
    data.dimensions='3D'
    data.bevel_depth=r
    data.bevel_resolution=2
    data.use_fill_caps=True
    s=data.splines.new('POLY')
    s.points.add(len(points)-1)
    for pt,p in zip(s.points,points):pt.co=(*p,1)
    o=bpy.data.objects.new('Piping',data)
    sc.collection.objects.link(o)
    return finish(o,m,parent=parent)
def rim(p,d,r,m,b=.06,uv=False):
    w,h,t=d
    path=[]
    for sx,sy,offset in [(1,1,0),(-1,1,pi/2),(-1,-1,pi),(1,-1,3*pi/2)]:
        for a in np.linspace(offset,offset+pi/2,16):
            path.append((sx*(w/2-r)+r*cos(a),sy*(h/2-r)+r*sin(a)))
    n=len(path)
    pts=[(x,y,z) for z in [-t/2,t/2] for x,y in path]
    f=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    f+=[tuple(reversed(range(n))),tuple(range(n,n*2))]
    tex=[(x/w+.5,y/h+.5) for x,y,z in pts] if uv else None
    o=mesh('Radius',pts,f,m,tex)
    o.location=p
    for face in o.data.polygons[-2:]:face.use_smooth=False
    return finish(o,None,b)

def sweep(floor,m):
    # Radius fillet between the seamless cyclorama floor and its wall.
    contour=[(-3100,floor),(450,floor)]
    contour.extend((450+260*sin(t),floor+260*(1-cos(t))) for t in np.linspace(.035,pi/2,52))
    contour.append((710,1600))
    points=[(x,y,z) for y,z in contour for x in [-3400,3400]]
    mesh('Infinity wall',points,[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(contour)-1)],m)

metal=mat('Aluminium' ,(.62,.68,.74),.24,.91,.09)
dark=mat('PVD',(.052,.071,.09),.27,.79)
black=mat('Black',(.004,.007,.012),.2,.18)
soft=mat('Silicone',(.019,.027,.04),.52,grain=.3)
gold=mat('Brass',(.77,.37,.095),.28,.74,.09)
red=mat('Vermilion',(.86,.066,.012),.27,.12,grain=.11,coat=.24)
teal=mat('Sea',(.008,.19,.18),.31,.19,grain=.12)
ivory=mat('Enamel',(.86,.81,.69),.29,grain=.14)
M,N=cache['u'].shape
if scene=='protector':
    sweep(-9,mat('Graphite',(.098,.121,.151),.54,grain=.42))
    rim((0,0,-4.8),(154,75,8.4),11,metal,.98)
    rim((0,0,-.78),(153.65,74.65,.91),10.7,dark,.28)
    rim((0,0,-.34),(152.6,73.6,.34),10.2,black,.13)
    screen=mat('OLED',(.02,.04,.1),.24,.035)
    y,x=np.mgrid[-1:1:640j,-1:1:1280j]
    rgb=np.zeros((*x.shape,3))+[.003,.008,.041]
    for k,pigment in enumerate([(.031,.063,.33),(.049,.236,.72),(.103,.82,.77),(.019,.14,.50),(.196,.052,.46),(.86,.21,.26)]):
        dist=np.hypot(x+.35-.22*k,.52*y-.64+.23*k)-(.9-.066*k)
        rgb+=np.exp(-abs(dist[...,None])*(np.where(dist>0,49,7)[...,None]))*pigment
    art(screen,rgb,.48)
    rim((0,0,-.136),(149,70,.058),8.9,screen,0,True)
    rim((64,0,-.078),(4.64,16,.042),2.3,black,0)
    cyl((64,5,-.045),1.43,.026,dark,0)
    cyl((64,5,-.026),1.08,.024,mat('Optics',(.011,.028,.115),.08,.45),0)
    for x,y,w in [(14,-37.82,17),(32,37.82,11),(17,37.82,11)]:
        solid((x,y,-4.8),(w,.95,2.7),dark,.42)
    for x in [-55,55]:
        for y in [-37.49,37.49]:solid((x,y,-4.8),(1.32,.1,6.7),soft,.028)
    for y in [-20,-17,-14,-11,11,14,17,20]:
        cyl((-77,y,-4.9),.88,.09,black,0,(0,pi/2,0))
    solid((-77,0,-4.9),(.16,10.1,3.2),black,.073)
    grip=empty()
    # Soft pull tab and paired, tapered stainless tweezer blades.
    for sign in [-1,1]:
        thread([(0,0,.68*sign),(-5,-7,3+.76*sign),(-11,-14,10+2.5*sign),(-31,-42,46+2.2*sign),(-36,-48,54)],1.04,metal,grip)
        solid((-2,-2,1.14*sign),(5,5,.85),soft,.27,grip)
    thread([(1,1,-.1),(-1.3,-1.5,.04),(-4.7,-5,.85)],1.96,red,grip)
    sheetmat=mat('Optical PET',(.145,.56,.73),.21,.1,alpha=.34,coat=.16)
    # A wetting contrast localized by interpolation across actual bond transitions.
    nt=sheetmat.node_tree
    att=nt.nodes.new('ShaderNodeAttribute')
    att.attribute_name='wet'
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    cr=ramp.color_ramp
    cr.elements[0].color=(.14,.48,.67,.34)
    cr.elements[1].color=(.026,.17,.24,.13)
    for pos,c in [(.27,(.16,.52,.71,.34)),(.48,(.78,1.,1.,.94)),(.62,(.052,.75,.83,.87)),(.74,(.023,.095,.16,.44))]:
        cr.elements.new(pos).color=c
    nt.links.new(att.outputs[2],ramp.inputs[0])
    sh=nt.nodes.get('Principled BSDF')
    nt.links.new(ramp.outputs[0],sh.inputs['Base Color'])
    nt.links.new(ramp.outputs[1],sh.inputs['Alpha'])
elif scene=='tape':
    kraft=mat('Kraft',(.46,.231,.092),.62,grain=.68)
    edge=mat('Pulp',(.62,.38,.172),.66,grain=.7)
    shade=mat('Raw cardboard',(.212,.099,.036),.73,grain=.63)
    sweep(-128,mat('Slate',(.052,.103,.128),.56,grain=.29))
    solid((0,0,-66.05),(310,204,123.9),kraft,1.1)
    for sign in [-1,1]:
        for z in [-3.88,-.33]:
            solid((0,51.44*sign,z),(310,101.14,.5),kraft,.19)
        solid((0,52.8*sign,-2.1),(307,96.8,3.15),shade,.08)
        for y in [1.39,101.42]:
            thread([(x,sign*y,-2+1.46*sin(1.3*x)) for x in np.linspace(-154.85,154.85,1720)],.20,edge)
        thread([(-154,sign*102,-4.45),(154,sign*102,-4.45)],.26,shade)
    reel=empty()
    resin=mat('Honey resin',(.67,.31,.061),.22,.06,grain=.13,coat=.36)
    for r,R,h,m in [(35,46.78,20,resin),(32.7,35,20.25,edge),(32.5,32.75,20.31,ivory)]:
        lathe([(r,-h),(R-.15,-h),(R,-h+.2),(R,h-.2),(R-.15,h),(r,h),(r,-h)],m,reel,Y)
    for i in range(13):
        rad=35.53+i*.88
        for sign in [-1,1]:
            lathe([(rad,20.02*sign),(rad+.15,20.02*sign)],edge if i%3 else shade,reel,Y)
    for i in range(16):
        a=i*pi/8
        o=solid((32.49*cos(a),0,32.49*sin(a)),(.13,34,1.8),teal,.03,reel)
        o.rotation_euler[1]=-a
    # Bearing held by a rigid return arm, on the back of the dispenser.
    lathe([(29.3,13),(32.59,13),(32.59,20.7),(29.3,20.7),(29.3,13)],red,reel,Y)
    for a in np.arange(3)*pi*2/3:
        spoke=solid((17.8*cos(a),16,17.8*sin(a)),(26,5.7,5.8),red,1.47,reel)
        spoke.rotation_euler[1]=-a
    cyl((0,15.5,0),10,10,red,.92,Y,reel)
    cyl((0,10.2,0),7.53,3,metal,.35,Y,reel)
    cyl((0,8.4,0),3.89,1.96,dark,.48,Y,reel)
    roller=empty()
    cyl((96,26,50.17),6.52,19,metal,.51,Y,roller)
    thread([(0,28,0),(19,28,19),(61,28,45),(96,28,50.17)],5.4,red,roller)
    cyl((0,0,0),12.85,50,soft,.89,Y,roller)
    for s in [-1,1]:
        for r,h,k,m in [(10.8,2,red,25.25),(7,1.6,metal,26.43),(4.2,3,dark,27.8),(2.1,1.2,metal,29.)]:
            cyl((0,s*m,0),r,h,k,.32,Y,roller)
        thread([(0,s*28,0),(-11,s*28,14),(-21,s*28,29),(-21,s*20,29)],2.27,metal,roller)
    cyl((-21,0,29),6.4,45,red,.97,Y,roller)
    sheetmat=mat('BOPP',(.75,.35,.078),.21,.06,grain=.14,alpha=.64,coat=.46)
else:
    body=mat('Juniper glaze',(.009,.102,.082),.193,.18,grain=.055,coat=.46)
    sweep(-68,mat('Tufa',(.43,.315,.20),.64,grain=.42))
    profile=[(0,-68),(35,-68),(37,-67.86),(39,-66.92),(40,-65.47),(40.56,-63.91),(40.86,-61),(40.86,49)]
    profile.extend([(18+22.86*cos(a),49+23*sin(a)) for a in np.linspace(.02,pi/2,30)])
    profile.extend([(17.9,72.3),(17.3,73),(17,74.2),(17,84),(17.4,85),(17.4,91),(0,91)])
    lathe(profile,body)
    for z in [-61,-59,-57,-55,-53,-51,-49,46,48]:
        lathe([(40.8,z-.6),(41.16,z-.3),(41.25,z),(41.16,z+.3),(40.8,z+.6)],body)
    cyl((0,0,82),18.66,4.64,gold,.52)
    cyl((0,0,95),18.91,20.8,dark,.85)
    cyl((0,0,105.46),17.66,.67,gold,.26)
    for a in np.arange(96)*pi/48:
        cyl((18.82*cos(a),18.82*sin(a),95.5),.37,17.5,dark,.12)
    roller=empty()
    cyl((0,0,0),13.84,89,ivory,.8,parent=roller)
    for s in [-1,1]:
        cyl((0,0,44.54*s),12.13,2,teal,.53,parent=roller)
        cyl((0,0,45.7*s),8.8,1.31,gold,.32,parent=roller)
    cyl((0,0,25),4.86,146,metal,.46,parent=roller)
    cyl((0,0,93),8.17,58,teal,1.4,parent=roller)
    cyl((0,0,66),8.27,2.67,gold,.36,parent=roller)
    sheetmat=mat('Printed stock',(.93,.82,.62),.49,grain=.39)
    y,x=np.mgrid[-41:41:800j,-59:59:1152j]
    rgb=np.zeros((*x.shape,3))+[.93,.808,.56]
    ink=(.009,.072,.064)
    leaf=(.023,.22,.135)
    light=(.21,.42,.157)
    orange=(1.,.18,.011)
    lemon=(1.,.57,.044)
    cream=(1.,.911,.703)
    def draw(mask,c):rgb[mask]=c
    def oval(X,A,B,C,ang,c,pointed=False):
        a=radians(ang)
        u=((x-X)*cos(a)+(y-A)*sin(a))/B
        v=(-(x-X)*sin(a)+(y-A)*cos(a))/C
        draw(u*u+(np.abs(v) if pointed else v*v)<1,c)
        return u,v
    draw((abs(x)>56)|(abs(y)>38),ink)
    draw((abs(abs(y)-36.5)<.29)|(abs(abs(x)-54.5)<.29),(.65,.31,.049))
    for k in range(-4,5):
        draw((abs(x)<53)&(abs(y)<36)&(abs(y+27.5+.86*k+3.1*np.sin(x*.153+.086*k))<.165),leaf)
    oval(-4,5,26,26,0,lemon)
    for px,py,ang,size in [(-31,21,33,18),(-40,9,80,14),(-38,-5,158,15),(28,19,154,17),(38,12,65,13),(35,-11,36,18),(22,-17,171,17),(-28,-19,22,16),(-5,22,52,14),(12,22,14,14)]:
        u,v=oval(px,py,size,size*.39,ang,ink,True)
        draw((u*u+abs(v)<1)&(v>.05*u),leaf)
        draw((abs(u)<.80)&(abs(v-.05*u)<.019),light)
    oval(-11,-2,17.9,17.8,0,orange)
    oval(-19,3,6,3,54,lemon)
    oval(11,-6,16.38,16.38,0,orange)
    oval(11,-6,15.17,15.17,0,cream)
    r=np.hypot(x-11,y+6)
    phi=np.arctan2(y+6,x-11)
    draw((r<13.61)&(r>1.46)&(abs(np.sin(phi*5))*r>1.58),(.99,.256,.017))
    for a in np.arange(10)*pi/5+.31:
        oval(11+4.25*cos(a),-6+4.25*sin(a),1.3,.38,a*180/pi,cream)
    for px,py in [(-45,26),(42,-19),(25,28),(-47,-13)]:
        for a in np.arange(5)*2*pi/5:
            oval(px+2.68*cos(a),py+2.68*sin(a),2.41,1.08,a*180/pi,orange)
        oval(px,py,1.4,1.4,0,ink)
    rgb*=np.random.default_rng(821).normal(1,.053,x.shape)[...,None]
    art(sheetmat,rgb)

positions=cache['xyz']
bond=cache['bond']
drives=cache['drive']
def world(p):
    if scene=='label':return np.stack((p[...,0],-p[...,2],p[...,1]),-1)
    return p
faces=[(i*N+j,(i+1)*N+j,(i+1)*N+j+1,i*N+j+1) for i in range(M-1) for j in range(N-1)]
uv=[(i/(M-1),j/(N-1)) for i in range(M) for j in range(N)]
sheet=mesh('Lamina',world(positions[0]).reshape(-1,3).tolist(),faces,sheetmat,uv)
wet=sheet.data.attributes.new('wet','FLOAT','POINT')
sm=sheet.modifiers.new('Surface','SUBSURF')
sm.levels=sm.render_levels=2
so=sheet.modifiers.new('Gauge','SOLIDIFY')
so.thickness={'label':.16,'protector':.125,'tape':.119}[scene]
so.offset=0
if scene=='protector':
    so.material_offset_rim=1
    sheet.data.materials.append(mat('Cut rim',(.21,.92,.99),.2,.48))
    # Offset-free boundary highlight follows the sheet's outer two rails.
    rail=mat('Edge scattering',(.24,.72,.86),.21,.39)
    rails=[thread(positions[0,:,j],.182,rail) for j in [0,-1]]
def camera(target,axis,span,lens):
    camdata.lens=lens
    cam.location=Vector(target)+Vector(axis).normalized()*(span*lens/36)
    aim(cam,target)
def update(f):
    t=f/143
    p=world(positions[f])
    sheet.data.vertices.foreach_set('co',p.astype('f').ravel())
    mask=(bond[f]==1).astype('f')
    if scene=='protector':
        # Anti-alias only the optical boundary across one material cell.
        pad=np.pad(mask,1,mode='edge')
        mask=.36*mask+.16*(pad[2:,1:-1]+pad[:-2,1:-1]+pad[1:-1,2:]+pad[1:-1,:-2])
    wet.data.foreach_set('value',mask.ravel())
    sheet.data.update()
    a,c=drives[f]
    if scene=='protector':
        grip.location=p[0,0]
        for j,o in zip([0,-1],rails):
            for pt,q in zip(o.data.splines[0].points,p[:,j]):pt.co=(*q,1)
        camera((-4+20*t,-2,4+65*t*t),(.21+.97*t,1,1.48-.68*t),186+43*t,62)
    elif scene=='tape':
        roller.location=(a[0],0,a[2])
        reel.location=(c[0],0,c[2])
        reel.rotation_euler[1]=-c[1]
        camera((a[0]+47-7*t,0,41),(-.59+.63*t,-1,.64-.18*t),251-12*sin(t*pi),59)
    else:
        roller.location=(a[0],-a[2],0)
        camera((19*(1-t),-15,8),(-.63+1.14*t,-1,.279+.062*sin(pi*t)),223-15*sin(pi*t),69)
indices=list(map(int,os.environ['STILLS'].split(','))) if os.getenv('STILLS') else range(int(lo),int(hi))
meta=dict(scene=scene,blender=bpy.app.version_string,width=int(width),spp=int(spp),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),engine='Cycles OptiX')
(out/f'render_{lo}_{hi}_{width}.json').write_text(json.dumps(meta,indent=2))
for f in indices:
    update(f)
    sc.render.filepath=str(frames/f'{f:04d}.png')
    bpy.ops.render.render(write_still=True)

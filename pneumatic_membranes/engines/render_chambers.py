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
sc.world.node_tree.nodes.get('Background').inputs[0].default_value=(.32,.41,.55,1)
sc.world.node_tree.nodes.get('Background').inputs[1].default_value=.43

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

def sheet(name,transparent,reflectance,opacity):
    m=pbr(name,reflectance,.123,.39,.0035,48.,.48)
    n=m.node_tree.nodes
    l=m.node_tree.links.new
    bs=n.get('Principled BSDF')
    tr=n.new('ShaderNodeBsdfTransparent')
    tr.inputs[0].default_value=(*transparent,1)
    fr=n.new('ShaderNodeFresnel')
    fr.inputs['IOR'].default_value=1.51
    mix=n.new('ShaderNodeMixShader')
    add=n.new('ShaderNodeMath')
    add.operation='ADD'
    add.use_clamp=True
    add.inputs[1].default_value=opacity
    l(fr.outputs[0],add.inputs[0])
    l(add.outputs[0],mix.inputs[0])
    l(tr.outputs[0],mix.inputs[1])
    l(bs.outputs[0],mix.inputs[2])
    l(mix.outputs[0],n.get('Material Output').inputs[0])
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

def sweep(points,r,mat):
    d=bpy.data.curves.new('Vacuum line','CURVE')
    d.dimensions='3D'
    d.resolution_u=32
    d.bevel_depth=r
    d.bevel_resolution=6
    spline=d.splines.new('BEZIER')
    spline.bezier_points.add(len(points)-1)
    for co,q in zip(points,spline.bezier_points):
        q.co=co
        q.handle_left_type=q.handle_right_type='AUTO'
    obj=bpy.data.objects.new('Hose',d)
    sc.collection.objects.link(obj)
    obj.data.materials.append(mat)

black=pbr('Fluorocarbon',(.011,.017,.024),.38,.12,.0008)
steel=pbr('Ground steel',(.48,.53,.57),.221,.94,.00034,430)
chrome=pbr('Diamond polish',(.77,.81,.87),.102,.98)
bronze=pbr('Oil bronze',(.78,.376,.105),.284,.86,.00061)
alloy=pbr('Forged steel',(.175,.21,.234),.39,.83,.002,225.)
rim=pbr('Gunmetal',(.046,.066,.084),.239,.78)
aqua=pbr('Pigmented flange',(.087,.466,.52),.286,.32,.00074,215.,.32)
mint=pbr('Weld crown',(.35,.72,.73),.193,.31,.00041)
orange=pbr('Pump latch',(.91,.132,.018),.31,.16,.00041,270.,.27)

def flange(L,W):
    for direction in [-1,1]:
        for u,r,mat in [(.032,.078,aqua),(.013,.005,mint),(.028,.003,mint),(.059,.007,mint)]:
            block(0.,direction*(W+u),-.0004,2*L+2*u+r,r,.011,mat,.0021)
            block(direction*(L+u),0.,-.0004,r,2*W+2*u+r,.011,mat,.0021)
    # Diamond knurl imprint in the heat-sealed flange.
    verts=[]; faces=[]
    for d in (-1,1):
        for axis,H,B in [(0,L,W),(1,W,L)]:
            for c in np.arange(-H,H,.017):
                idx=len(verts)
                for a,b,z in [(0.,-.010,.005),(.005,0.,.0053),(0.,.01,.005),(-.005,0.,.0053),(0.,0.,.007)]:
                    x,y=c+a,d*(B+.044+b)
                    verts.append((y,x,z) if axis else (x,y,z))
                for j in range(4):faces.append([idx+j,idx+(j+1)%4,idx+4])
    mesh('Seal knurl',verts,faces,mint,True)

def rod():
    for x,i,r,h in [(-.63,.215,.405,.35),(.72,.115,.263,.285)]:
        turn(x,0.,[(i+.033,0.),(r-.021,0.),(r,.021),(r,h-.025),(r-.025,h),(i+.033,h)],alloy)
        ring(x,0.,0.,i,i+.033,h-.0005,bronze,.005)
        ring(x,0.,h-.003,i+.034,r-.026,.004,steel,.001)
        for radius in (i+.045,r-.048,r-.042):
            ring(x,0.,h+.001,radius,radius+.002,.001,chrome,.0002)
        for a in np.arange(8)*pi/4+pi/8:
            radius=(r+i)/2+.005
            px=x+cos(a)*radius
            py=sin(a)*radius
            cyl((px,py,h+.0017),.015,.001,rim,.00035)
            cyl((px,py,h+.0026),.010,.001,black,.0002,n=6)
    for lo,hi,height,mat in [(-1.,1.,.196,alloy),(-1.,-.72,.248,steel),(.72,1.,.248,steel)]:
        v=[(x,f*(.169-.055*x),z) for z in [0.,height] for x,f in [(-.36,lo),(.55,lo),(.55,hi),(-.36,hi)]]
        t=[(0,3,2,1),(4,5,6,7)]+[(k,(k+1)%4,(k+1)%4+4,k+4) for k in range(4)]
        edge(mesh('Web',v,t,mat),.014)
    # Split bearing cap shoulders.
    for d in (-1.,1.):
        block(-.827,d*.284,.148,.127,.066,.178,alloy,.012)
        for dx in [-.044,.044]:
            cyl((-.82+dx,d*.284,.15),.043,.03,steel,.003,'x',6)

def vacuum():
    block(0,0,-.048,2.92,2.01,.08,rim,.031)
    block(0,0,-.009,2.837,1.937,.015,pbr('Backing',(.18,.36,.39),.43,.24,.00084),.005)
    flange(1.35,.9)
    rod()
    x,y=1.097,.943
    block(x,y,-.019,.31,.165,.067,black,.023)
    for z,r,h,mat in [(.014,.102,.03,steel),(.034,.086,.034,rim),(.059,.077,.023,orange),(.086,.063,.041,rim),(.106,.067,.019,steel)]:
        cyl((x,y,z),r,h,mat,.005)
    sweep([(x,y,.112),(x,y,.235),(1.18,1.094,.31),(1.63,1.285,.144),(2.77,1.585,.088),(5.34,2.55,.106)],.041,black)
    for j in range(4):cyl((x,y,.119+.015*j),.047-j*.001,.01,rim,.002)
    return sheet('EVOH multilayer',(.919,.982,.994),(.23,.61,.71),.125)

def balloon():
    cyl((0.,0.,-.045),.31,.09,rim,.003)
    cyl((0.,0.,-.0225),.245,.046,steel,.003)
    cyl((0.,0.,.008),.108,.029,black,.004)
    red=pbr('Coral latex',(.78,.023,.039),.298,.03,.0006,295.,.36)
    ring(0.,0.,.013,.091,.139,.023,red,.009)
    orb((.965,0.,1.39),.097,chrome)
    for x,r,l,mat in [(1.19,.097,.45,steel),(1.42,.125,.14,bronze),(1.529,.159,.14,rim),(2.39,.112,1.67,steel)]:
        cyl((x,0.,1.39),r,l,mat,.009,'x')
    for x in [1.365,1.392,1.419]:
        cyl((x,0.,1.39),.127,.009,rim,.002,'x')
    return red

def check_valve():
    # The flattened air-inlet tail projects beyond the clamped edge.
    x=.716
    block(x,-1.013,.0,.282,.226,.009,aqua,.004)
    block(x,-1.035,.006,.208,.176,.005,rim,.0024)
    block(x,-1.032,.01,.167,.164,.004,orange,.0018)
    for d in [-1,1]:
        for shift in [.116,.128]:
            block(x+shift*d,-1.021,.008,.005,.192,.006,mint,.002)
    for j in range(3):
        block(x,-1.063-j*.022,.013,.165,.005,.004,bronze,.001)
    block(x,-.957,.016,.23,.06,.009,mint,.003)
    # Interrupted emboss rows in the wide thermal flanges.
    vs=[];fs=[]
    for sign in (-1,1):
        for axis,length,offset in [(0,1.15,.92),(1,.92,1.15)]:
            for c in np.arange(-length+.04,length-.03,.048):
                if sign<0 and axis==0 and abs(c-x)<.163:continue
                j=len(vs)
                for p,q in [(-.016,-.009),(.014,-.009),(.017,.009),(-.013,.009)]:
                    a,b=c+p,sign*(offset+.043)+q
                    vs.append((b,a,.0075) if axis else (a,b,.0075))
                fs.append([j,j+1,j+2,j+3])
    mesh('Interrupted sonic weld',vs,fs,rim)

def cushion():
    block(0.,0.,-.041,2.516,2.068,.074,steel,.025)
    block(0.,0.,-.011,2.44,1.98,.021,pbr('Back sheet',(.033,.205,.263),.31,.25,.00097),.008)
    flange(1.15,.92)
    check_valve()
    group=bpy.data.objects.new('Drop weight',None)
    sc.collection.objects.link(group)
    copper=pbr('Copper anvil',(.76,.206,.058),.238,.84,.00053,510.,.154)
    orb((0.,0.,0.),.5,copper).parent=group
    for z,r,h,mat in [(.487,.167,.053,black),(.521,.157,.063,steel),(.563,.141,.053,rim),
                        (1.97,.065,2.8,chrome),(.602,.109,.041,bronze)]:
        cyl((0.,0.,z),r,h,mat,.007).parent=group
    for k in range(8):cyl((0.,0.,.73+k*.118),.0654,.009,rim,.001).parent=group
    return sheet('Air cell',(.58,.945,.996),(.074,.561,.662),.317),group

if scene=='pack':
    mat=vacuum()
    ground=(.049,.067,.093)
    floor=-.088
elif scene=='balloon':
    mat=balloon()
    ground=(.26,.385,.448)
    floor=-.002
else:
    mat,plunger=cushion()
    ground=(.242,.292,.344)
    floor=-.078
block(0,0,floor-.063,200.,200.,.126,pbr('Microcement',ground,.52,.027,.0017,178.))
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
light((-2.65,-2.4,4.4),(0,0,0),2.9,1.53,312.,(1.,.873,.731),.28)
light((2.57,.64,2.68),(0,0,.25),.41,3.,172.,(.699,.865,1.))
light((-.93,2.8,3.),(0,0,.5),3.2,.31,220.,(.875,.96,1.),.31)
light((-3.,.88,1.23),(0,0,.57),.31,2.4,74.,(.791,.921,1.))
if scene=='balloon':
    light((0,3.,4.),(0,3.,0),4.,4.,240.,(1.,.97,.885))
camera=bpy.data.cameras.new('Product')
cam=bpy.data.objects.new('Product',camera)
sc.collection.objects.link(cam)
sc.camera=cam
camera.lens=61.
def view(i):
    t=i/143.
    ease=.5-.5*cos(pi*t)
    if scene=='pack':
        az,el,span=-.36+.56*ease,.81+.29*ease,3.98-.30*ease
        target=(.02,.0,.121)
    elif scene=='balloon':
        az,el,span=-.22+.49*ease,.357+.043*ease,3.43
        drop=np.clip((i-event+1)/33.,0.,1.) if event>=0 else 0.
        follow=drop**2*(3.-2.*drop)
        el+=.36*follow
        target=(-.089,0.,1.13-.79*follow)
        span-=.39*follow
    else:
        az,el,span=.485-.772*ease,.454+.123*ease,3.96
        closeup=sin(pi*t)**2
        span-=.36*closeup
        el-=.122*closeup
        target=(0.,0.,.87-.222*closeup)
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
            mod.thickness=.004
            mod.offset=-1.
        prev=total
    else:
        surface.data.vertices.foreach_set('co',X[i].ravel())
        surface.data.update()
    if scene=='cushion':plunger.location.z=float(state['weight'][i])
    view(i)
    sc.render.filepath=str(out/f'frames/{i:04d}.png')
    bpy.ops.render.render(write_still=True)
(out/f'render_{frames[0]:04d}_{frames[-1]:04d}.json').write_text(json.dumps(dict(
    scene=scene,indices=frames,width=width,samples=samples,backend='Cycles OptiX',
    blender=bpy.app.version_string,seed=113,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))

"""Dynamic Duo offline renderer. Run in background Blender 4 with Cycles."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from math import cos, sin, radians

import bpy
from mathutils import Vector
import numpy as np


def aim(ob, target):
    ob.rotation_euler = (Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()


def area(name,pos,target,size,color,power):
    src = bpy.data.lights.new(name, 'AREA')
    src.energy = power
    src.shape = 'RECTANGLE'
    src.size,src.size_y = size
    src.color = color
    ob = bpy.data.objects.new(name,src)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = pos
    aim(ob,target)
    return ob


def shader(name, base, roughness,metal=0):
    m = bpy.data.materials.new(name)
    m.use_nodes=True
    n = m.node_tree.nodes
    p = n.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*base,1)
    p.inputs['Roughness'].default_value=roughness
    p.inputs['Metallic'].default_value=metal
    return m


def glass(name,ior,color,shadow,rough):
    # Shadow-ray transmission approximates direct caustic illumination on
    # the cloth. All camera, glossy and refracted paths use the dielectric.
    m = bpy.data.materials.new(name)
    m.use_nodes=True
    n = m.node_tree.nodes
    link = m.node_tree.links.new
    n.clear()
    g = n.new('ShaderNodeBsdfPrincipled')
    g.inputs['Transmission Weight'].default_value=1.
    g.inputs['IOR'].default_value=ior
    g.inputs['Base Color'].default_value=(*color,1)
    g.inputs['Roughness'].default_value=rough
    tr = n.new('ShaderNodeBsdfTransparent')
    tr.inputs[0].default_value=(*shadow,1)
    mix = n.new('ShaderNodeMixShader')
    link(n.new('ShaderNodeLightPath').outputs['Is Shadow Ray'],mix.inputs[0])
    link(g.outputs[0],mix.inputs[1])
    link(tr.outputs[0],mix.inputs[2])
    link(mix.outputs[0],n.new('ShaderNodeOutputMaterial').inputs[0])
    return m


def cotton(name,base,art=None):
    m = shader(name,base,.73)
    n = m.node_tree.nodes
    link = m.node_tree.links.new
    p=n.get('Principled BSDF')
    p.inputs['Sheen Weight'].default_value=.18
    if art:
        tx=n.new('ShaderNodeTexImage')
        tx.image=bpy.data.images.load(str(art.resolve()))
        link(tx.outputs[0],p.inputs[0])
        bump=n.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.19
        bump.inputs['Distance'].default_value=.000075
        link(tx.outputs[0],bump.inputs['Height'])
        link(bump.outputs[0],p.inputs['Normal'])
    return m


def mesh(name,x,f,mat,uv=None,smooth=True):
    m=bpy.data.meshes.new(name)
    m.vertices.add(len(x))
    m.vertices.foreach_set('co',np.asarray(x,dtype='f').ravel())
    m.loops.add(f.size)
    m.loops.foreach_set('vertex_index',np.asarray(f,dtype='i').ravel())
    m.polygons.add(len(f))
    m.polygons.foreach_set('loop_start',np.arange(0,f.size,f.shape[1],dtype='i'))
    if smooth:
        m.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    m.update()
    if uv is not None:
        layer=m.uv_layers.new()
        layer.data.foreach_set('uv',np.asarray(uv[f.ravel()],dtype='f').ravel())
    m.materials.append(mat)
    o=bpy.data.objects.new(name,m)
    bpy.context.scene.collection.objects.link(o)
    return o


def cloth(state,static,m,repeat):
    uv=static['uv']*repeat
    o=mesh('Textile',state['fem'],static['faces'],m,uv)
    thick=o.modifiers.new('Two-ply selvedge','SOLIDIFY')
    thick.thickness=.00055
    thick.offset=0.
    return o



def marble():
    m=shader('Veined limestone',(.5,.5,.5),.38)
    n=m.node_tree.nodes
    link=m.node_tree.links.new
    coord=n.new('ShaderNodeTexCoord').outputs['Object']
    noise=n.new('ShaderNodeTexNoise')
    link(coord,noise.inputs['Vector'])
    noise.inputs['Scale'].default_value=12.
    noise.inputs['Detail'].default_value=6.
    distort=n.new('ShaderNodeVectorMath')
    distort.operation='SCALE'
    distort.inputs['Scale'].default_value=.146
    link(noise.outputs['Color'],distort.inputs[0])
    add=n.new('ShaderNodeVectorMath')
    add.operation='ADD'
    link(coord,add.inputs[0])
    link(distort.outputs[0],add.inputs[1])
    vein=n.new('ShaderNodeTexVoronoi')
    vein.feature='DISTANCE_TO_EDGE'
    vein.inputs['Scale'].default_value=4.1
    link(add.outputs[0],vein.inputs['Vector'])
    ramp=n.new('ShaderNodeValToRGB')
    for el,pos,col in zip(ramp.color_ramp.elements,(.001,.014),[(.21,.20,.21),(.39,.38,.39)]):
        el.position=pos
        el.color=(*col,1.)
    ramp.color_ramp.elements.new(.065).color=(.421,.41,.43,1.)
    link(vein.outputs['Distance'],ramp.inputs[0])
    link(ramp.outputs[0],n['Principled BSDF'].inputs[0])
    return m


def grains_material():
    m=shader('Mineral grains',(.5,.5,.5),.68)
    n=m.node_tree.nodes
    a=n.new('ShaderNodeAttribute')
    a.attribute_name='pigment'
    m.node_tree.links.new(a.outputs[0],n['Principled BSDF'].inputs[0])
    return m


sys.path.insert(0,str(Path(__file__).resolve().parent))


def grains(p,v,samples,cache,m,args):
    pts,rgb,radii=samples.points(p,v,cache,args.sand_shutter_ms,args.sample_scale,args.radius_scale)
    ob=mesh('Coloured sand',pts,np.empty((0,3),'i'),m)
    a=ob.data.attributes.new('pigment','FLOAT_VECTOR','POINT')
    a.data.foreach_set('vector',rgb.ravel())
    ob.data.attributes.new('optical_radius','FLOAT','POINT').data.foreach_set('value',radii)
    # Geometry Nodes points have native spherical intersections in Cycles.
    name='Sample grains'
    if name not in bpy.data.node_groups:
        g=bpy.data.node_groups.new(name,'GeometryNodeTree')
        for io in ['INPUT','OUTPUT']:
            g.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
        points=g.nodes.new('GeometryNodeMeshToPoints')
        radius=g.nodes.new('GeometryNodeInputNamedAttribute')
        radius.data_type='FLOAT'
        radius.inputs['Name'].default_value='optical_radius'
        g.links.new(radius.outputs['Attribute'],points.inputs['Radius'])
        g.links.new(g.nodes.new('NodeGroupInput').outputs[0],points.inputs[0])
        mat=g.nodes.new('GeometryNodeSetMaterial')
        mat.inputs['Material'].default_value=m
        g.links.new(points.outputs[0],mat.inputs[0])
        g.links.new(mat.outputs[0],g.nodes.new('NodeGroupOutput').inputs[0])
    ob.modifiers.new(name,'NODES').node_group=bpy.data.node_groups[name]
    return ob


def sand(sc,mats,data,i,u):
    sim,static,_=data[0]
    args=mats['sand_options']
    with np.load(sim/'frames'/f'{i:05d}.npz') as f:
        fabric=cloth(f,static,mats['cloth'],(4.1,4.1))
        if 'samples' not in mats:
            from sand_samples import GrainCloud
            mats['samples']=GrainCloud(f['color'],mats['spacing'])
        with np.load(args.samples/f'{i:05d}.npz') as cache:
            grains_ob=grains(f['x'],f['v'],mats['samples'],cache,mats['grains'],args)
        cfg=mats['cfg']
        lift=cfg.get('lift_z',.373)
        rise=np.clip((f['fem'][:,2].max()-.008)/lift,0.,1.)
        seconds=float(f['t'])
        release=np.clip((seconds-cfg.get('release',1.19))/.38,0.,1.)
        release=release**2*(3.-2.*release)
    delta=lift-.373
    pan=.078*release
    target=(pan,-pan,.049+(.088+.43*delta)*rise)
    width=.878+(.228+1.8*delta)*rise+.16*release
    azimuth=38.+38*u
    shot=args.sand_shot
    if shot=='auto':
        shot='wide' if cfg.get('pile_top',.233)>=.215 else (
            'flow' if cfg.get('opening',0.)>=.035 else 'late')
    if shot!='wide':
        # Follow the small charge up, then pull back to include the floor
        # in time for the first grains to pass through the openings.
        early=shot=='flow'
        lead,duration=(.44,.295) if early else (.035,.37)
        plunge=np.clip((seconds-cfg.get('lift_end',.88)+lead)/duration,0.,1.)
        plunge=plunge**2*(3.-2.*plunge)
        pan=.049*release
        target=(pan,-pan,.049+(.209+.48*delta-.102*plunge)*rise-.036*release)
        width=.878+(-.239+1.8*delta+.192*plunge)*rise+.19*release
        if early:
            # During the pour, an oblique view separates the jet
            # axes in projection. Ease further out as the cones accumulate.
            azimuth=38.+19*u+23.*(1.-max(0.,1.-u/.48)**2)
            width+=.071*plunge
    camera(sc.camera,target,azimuth+args.sand_yaw,31.-13*rise+3*u,width*args.sand_width)
    return [fabric,grains_ob]


def marine_set(cfg,floor,mats):
    backdrop=shader('Ceramic',(.41,.44,.48),.46)
    diffuse=backdrop.node_tree.nodes['Principled BSDF']
    diffuse.inputs['Emission Color'].default_value=(.67,.74,.78,1.)
    diffuse.inputs['Emission Strength'].default_value=.27
    floor.data.materials.append(backdrop)
    mats['liquid']=glass('Fresh water',1.333,(.62,.85,.91),(.86,.94,.95),.013)
    mats['hull']=shader('Brushed bronze',(.55,.292,.106),.205,.96)
    mats['shaft']=shader('Stainless steel',(.18,.17,.15),.155,.87)
    mats['screw']=shader('Nickel silver',(.22,.22,.23),.175,.91)
    mats['rim']=shader('Burnished edge',(.84,.48,.15),.215,.95)
    mats['level']=cfg['water_level']
    n=mats['hull'].node_tree.nodes
    link=mats['hull'].node_tree.links.new
    # Rest coordinates keep fine brushed marks attached to the moving hull.
    tx=n.new('ShaderNodeAttribute')
    tx.attribute_name='rolling_direction'
    noise=n.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=220.
    noise.inputs['Detail'].default_value=2.
    link(tx.outputs['Vector'],noise.inputs['Vector'])
    ramp=n.new('ShaderNodeValToRGB')
    for el,col in zip(ramp.color_ramp.elements,[(.071,.040,.013),(.28,.17,.066)]):
        el.color=(*col,1.)
    link(noise.outputs[0],ramp.inputs[0])
    link(ramp.outputs[0],n['Principled BSDF'].inputs[0])
    # Lighting spans the flume so the moving model crosses multiple highlights.
    area('Skylight',(.36,.82,1.02),(.36,0,.15),(1.65,.42),(.88,.95,1.),13.)
    area('Strip',(.4,-.5,.52),(.4,0,.19),(1.82,.062),(1.,.935,.79),3.3)
    area('Stern',(-.7,.22,.58),(.12,0,.15),(.42,.63),(.87,.97,1.),8.)
    area('Rim',(.36,.54,.39),(.36,0,.16),(1.46,.038),(1.,1.,1.),4.)
    area('Bow',(1.43,-.16,.43),(.52,0,.19),(.77,.61),(1.,.98,.95),6.)


def boat(sc,mats,data,i,u):
    sim,static,surface=data[0]
    if mats['boat_shot']=='track' and mats['boat_return']:
        # Near broadside, the bow wave sends light through many internal
        # reflections. Preserve its radiance instead of truncating those paths.
        deep=134/239<=i/max(1,mats['cfg'].get('timeline_frames',mats['cfg']['frames'])-1)<=164/239
        sc.cycles.max_bounces=28 if deep else 9
        sc.cycles.glossy_bounces=24 if deep else 4
        sc.cycles.transmission_bounces=26 if deep else 8
    with np.load(sim/'frames'/f'{i:05d}.npz') as state:
        xyz=state['fem']
    objects=[]
    for pid,key in enumerate(['hull','screw','shaft']):
        f=static['faces'][static['part']==pid]
        if pid==0:
            # Two-sided IPC end caps have inward winding. Make the surface
            # consistently outward-facing before applying shell thickness.
            cap=np.ptp(static['rest'][f,0],axis=1)<1.e-7
            f[cap]=f[cap,::-1]
        if pid==1 and 'blade_ids' in static:
            # The sleeve already has its inner and outer surfaces. Only the
            # open propeller blades need thickness for optical highlights.
            blade=np.isin(f,static['blade_ids']).all(axis=1)
            objects.append(mesh('Bored hub',xyz,f[~blade],mats[key],smooth=False))
            f=f[blade]
        ob=mesh(key,xyz,f,mats[key],smooth=pid==1)
        if pid==0:
            attr=ob.data.attributes.new('rolling_direction','FLOAT_VECTOR','POINT')
            attr.data.foreach_set('vector',(static['rest']*[.6,11.,11.]).astype('f').ravel())
            ob.data.materials.append(mats['rim'])
            center=xyz[np.unique(f)].mean(0)
        if pid!=2:
            s=ob.modifiers.new('Sheet thickness','SOLIDIFY')
            s.thickness=.0026 if pid==0 else .00092
            s.offset=-1. if pid==0 else 0.
            s.material_offset_rim=1 if pid==0 else 0
            edge=ob.modifiers.new('Rounded edge','BEVEL')
            edge.width=.00064 if pid==0 else .00034
            edge.segments=3
            edge.use_clamp_overlap=True
            edge.harden_normals=True
        objects.append(ob)
    with np.load(surface/f'{i:05d}.npz') as f:
        objects.append(mesh('Flume water',f['verts'],f['faces'],mats['liquid']))
    if mats['boat_shot']=='tank':
        c=mats['cfg']
        left,right=c['lower'][0],c['upper'][0]
        camera(sc.camera,(.5*(left+right),0.,mats['level']*.86),
               -1.7+3.4*u,2.6-3.4*u,(right-left)*(1.195-.036*u))
    else:
        # Hold the high view as the wake forms, then arc below the waterline.
        rise=0.
        if mats['boat_return']:
            phase=i/max(1,mats['cfg'].get('timeline_frames',mats['cfg']['frames'])-1)
            down=min(phase/.595,1.)
            u=down*down*(3.-2.*down)
            # Climb behind the stern as the screw spins down. Both arcs
            # meet the broadside hold with zero angular velocity.
            back=np.clip((phase-.62)/.38,0.,1.)
            rise=back**3*(10.+back*(6.*back-15.))
        t=np.clip((u-.18)/.58,0.,1.)
        dive=t*t*(3.-2.*t)
        camera(sc.camera,(center[0]-.012-.027*u-.022*rise,center[1],
                          .20*center[2]+.80*mats['level']-.012*(dive-rise)),
               -30.+41*u-50*rise,45.-7*u-43*dive+40*rise,.674+.076*u+.045*rise)
    return objects


def printed_silk(folder):
    m=shader('Rose madder silk',(1.,1.,1.),.66)
    n=m.node_tree.nodes
    link=m.node_tree.links.new
    p=n.get('Principled BSDF')
    p.inputs['Sheen Weight'].default_value=.105
    p.inputs['Sheen Roughness'].default_value=.47
    p.inputs['Specular IOR Level'].default_value=.29
    ink=n.new('ShaderNodeTexImage')
    ink.image=bpy.data.images.load(str((folder/'chintz.png').resolve()))
    link(ink.outputs[0],p.inputs['Base Color'])
    weave=n.new('ShaderNodeTexImage')
    weave.image=bpy.data.images.load(str((folder/'silk.png').resolve()))
    weave.image.colorspace_settings.name='Non-Color'
    scale=n.new('ShaderNodeVectorMath')
    scale.operation='SCALE'
    scale.inputs['Scale'].default_value=1.71
    link(n.new('ShaderNodeTexCoord').outputs['UV'],scale.inputs[0])
    link(scale.outputs[0],weave.inputs[0])
    bump=n.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.35
    bump.inputs['Distance'].default_value=.000087
    link(weave.outputs[0],bump.inputs['Height'])
    link(bump.outputs[0],p.inputs['Normal'])
    return m


def stripbox(name,pos,size,watt,color,angle=0.):
    ob=area(name,pos,(-.015,0,.137),size,color,watt)
    ob.rotation_euler.rotate_axis('Z',radians(angle))
    src=ob.data
    src.shape='ELLIPSE'
    ob.visible_transmission=name!='Tall diffuser'
    src.use_nodes=True
    n=src.node_tree.nodes
    link=src.node_tree.links.new
    shade=n.get('Emission')
    tx=n.new('ShaderNodeTexCoord')
    sub=n.new('ShaderNodeVectorMath')
    sub.operation='SUBTRACT'
    sub.inputs[1].default_value=(.5,.5,0.)
    link(tx.outputs['Generated'],sub.inputs[0])
    sub2=n.new('ShaderNodeVectorMath')
    sub2.operation='MULTIPLY'
    sub2.inputs[1].default_value=(2.,2.,0.)
    link(sub.outputs[0],sub2.inputs[0])
    l=n.new('ShaderNodeVectorMath')
    l.operation='LENGTH'
    link(sub2.outputs[0],l.inputs[0])
    fade=n.new('ShaderNodeValToRGB')
    fade.color_ramp.interpolation='EASE'
    for el,at,col in zip(fade.color_ramp.elements,(.2,1.),[(1.,1.,1.,1.),(.03,.03,.03,1.)]):
        el.position=at
        el.color=col
    link(l.outputs[1],fade.inputs[0])
    link(fade.outputs[0],shade.inputs['Color'])
    return ob


def confectionery(sc,sky,mats,args):
    mats['liquid']=glass('Linden honey',1.472,(.351,.277,.019),(.668,.616,.366),.056)
    honey=mats['liquid'].node_tree
    absorb=honey.nodes.new('ShaderNodeVolumeAbsorption')
    absorb.inputs['Color'].default_value=(.765,.655,.035,1.)
    absorb.inputs['Density'].default_value=9.
    honey.links.new(absorb.outputs[0],honey.nodes.get('Material Output').inputs['Volume'])
    mats['cloth']=[printed_silk(args.art)]
    sky.inputs['Strength'].default_value=1.06
    sc.view_settings.look='AgX - Medium High Contrast'
    sc.view_settings.exposure=.065
    sc.camera.data.dof.use_dof=True
    sc.camera.data.dof.aperture_fstop=23.
    stripbox('Tall diffuser',(.235,.315,.53),(.85,.204),14.1,(1.,.975,.935),-37.)
    stripbox('Narrow reflection',(-.15,.415,.49),(.59,.179),3.1,(.99,.995,1.),-25.)
    stripbox('Ribbon',(-.25,-.36,.47),(.55,.63),5.4,(.87,.945,1.),17.)
    stripbox('Side',(.395,-.23,.25),(.355,.51),4.1,(1.,.975,.91),6.)
    stripbox('Edge',(.33,.31,.36),(.86,.050),1.4,(.91,.96,1.),-41.)
    broad=area('Main scrim',(.19,.35,.455),(-.015,0,.132),(.68,.54),(1.,.977,.941),2.8)
    broad.visible_glossy=False
    broad.visible_transmission=False


def smooth_liquid_normals(o,x,f):
    """Filter area-weighted normals along the quad perimeter, retaining every vertex."""
    a,b,c,d=[x[i] for i in f.T]
    face_norm=np.cross(c-a,d-b)
    idx=f.ravel()
    target=np.roll(f,-1,axis=1).ravel()
    norm=np.bincount(idx).astype('f')
    normals=np.zeros((len(x),3))
    for col in f.T:
        for axis in range(3):
            normals[:,axis]+=np.bincount(col,weights=face_norm[:,axis],minlength=len(x))
    normals/=np.maximum(1.e-12,np.linalg.norm(normals,axis=1,keepdims=True))
    for it in range(7):
        for axis in range(3):
            normals[:,axis]=.45*normals[:,axis]+.55*np.bincount(idx,weights=normals[target,axis])/norm
    normals/=np.maximum(1.e-12,np.linalg.norm(normals,axis=1,keepdims=True))
    if hasattr(o.data,'use_auto_smooth'):
        o.data.use_auto_smooth=True
    o.data.normals_split_custom_set_from_vertices(normals.tolist())


def studio(args,cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.render.engine='CYCLES'
    sc.cycles.samples=args.spp
    sc.cycles.seed=104
    sc.cycles.use_animated_seed=False
    sc.cycles.use_denoising=True
    sc.cycles.denoiser='OPTIX' if args.device=='OPTIX' else 'OPENIMAGEDENOISE'
    if cfg['case']!='sand':
        sc.cycles.denoising_input_passes='RGB'
    sc.cycles.use_adaptive_sampling=True
    sc.cycles.adaptive_threshold=.021
    sc.cycles.max_bounces=9
    sc.cycles.diffuse_bounces=2
    sc.cycles.glossy_bounces=4
    sc.cycles.transmission_bounces=8
    sc.cycles.transparent_max_bounces=10
    sc.cycles.sample_clamp_indirect=6
    sc.cycles.blur_glossy=.3
    if args.device!='CPU':
        pref=bpy.context.preferences.addons['cycles'].preferences
        pref.compute_device_type=args.device
        pref.get_devices()
        for dev in pref.devices:
            dev.use=dev.type==args.device
        enabled=[dev.name for dev in pref.devices if dev.use]
        if not enabled:
            raise RuntimeError('No available '+args.device+' devices')
        print('Cycles',args.device,enabled,flush=True)
        sc.cycles.device='GPU'
    sc.render.use_persistent_data=True
    sc.render.resolution_percentage=100
    sc.render.resolution_x=args.width
    sc.render.resolution_y=round(args.width*9/16)
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'
    sc.render.image_settings.compression=10
    sc.view_settings.view_transform='AgX'
    sc.view_settings.look='AgX - Medium High Contrast'
    sc.world=bpy.data.worlds.new('Soft surround')
    sc.world.use_nodes=True
    sky=sc.world.node_tree.nodes['Background']
    sky.inputs['Color'].default_value=(.50,.52,.58,1.)
    sky.inputs['Strength'].default_value=.72
    bpy.ops.object.camera_add()
    sc.camera=bpy.context.object
    sc.camera.data.clip_start=.001
    sc.camera.data.clip_end=50.
    sc.camera.data.lens=62.
    bpy.ops.mesh.primitive_plane_add(size=35)
    floor=bpy.context.object
    mats={}
    if cfg['case']=='honey':
        floor.data.materials.append(shader('Porcelain',(.69,.70,.73),.58))
        mats['macro']=not args.lanes and args.honey_shot=='chintz' and cfg.get('aspect',1.)>1.1
        mats['liquid']=glass('Wildflower honey',1.472,(.221,.137,.007),(.617,.60,.30),.035)
        if mats['macro']:
            confectionery(sc,sky,mats,args)
        elif args.lanes:
            mats['liquid']=glass('Heather honey',1.472,(.365,.242,.018),(.767,.69,.365),.056)
            mats['cloth']=[cotton('Satin',col) for col in [(.38,.141,.778),(.268,.336,.763),(.19,.646,.581)]]
            for textile in mats['cloth']:
                satin=textile.node_tree.nodes['Principled BSDF']
                satin.inputs['Roughness'].default_value=.46
                satin.inputs['Specular IOR Level'].default_value=.24
                satin.inputs['Sheen Weight'].default_value=.28
                satin.inputs['Sheen Roughness'].default_value=.42
            sky.inputs['Strength'].default_value=.84
            sc.view_settings.exposure=.145
            scrim=area('Overhead',(-.15,.34,.89),(.02,0,.139),(1.08,.88),(1.,.98,.941),4.5)
            scrim.visible_glossy=False
            scrim.visible_transmission=False
            stripbox('First silk',(-.105,.619,.77),(1.42,.223),78.,(1.,.965,.926),-65.)
            stripbox('Second silk',(-.326,.566,.743),(1.42,.059),28.,(1.,.975,.945),-65.)
            stripbox('Fill',(.64,-.17,.46),(.88,.23),13.,(.87,.93,1.),0.)
            stripbox('Ridge strip',(-.57,.17,.58),(1.3,.235),60.,(1.,.975,.94),-21.)
            stripbox('Silk rim',(-.611,.148,.458),(1.26,.072),17.,(1.,.975,.94),-21.)
            stripbox('Bounce',(-.67,-.28,.37),(.52,.24),6.,(.91,.96,1.),20.)
        else:
            mats['cloth']=[cotton('Rose madder chintz',(1.,1.,1.),args.art/'chintz.png')]
            area('Softbox',(.17,.33,.58),(-.02,0,.14),(.41,.14),(1.,.97,.89),6.)
            area('Window',(-.5,-.1,.4),(-.02,0,.14),(.36,.27),(.87,.93,1.),3.)
            area('Strip',(.27,-.19,.36),(-.02,0,.14),(.099,.30),(1.,.97,.91),1.65)
    elif cfg['case']=='sand':
        sky.inputs['Strength'].default_value=.47
        mats['sand_options']=args
        floor.data.materials.append(marble())
        mats['grains']=grains_material()
        mats['spacing']=cfg['spacing']
        mats['cloth']=cotton('Hunting tartan',(1.,1.,1.),args.art/'tartan.png')
        area('Sun',(.06,-1.08,1.88),(0,0,.1),(.146,.155),(1.,.944,.91),72.)
        area('Silk',(.35,.37,.71),(0,0,.1),(.36,.49),(.88,.94,1.),3.8)
        area('Fill',(-.1,-.64,.43),(0,0,.1),(.47,.24),(.79,.87,1.),1.65)
    elif cfg['case']=='boat':
        sky.inputs['Strength'].default_value=.36
        mats['boat_shot']=args.boat_shot
        mats['boat_return']=args.boat_return
        # A white cyclorama behind the flume, with a curved transition
        # spanning the horizon as the lens descends to the waterline.
        theta=np.linspace(0.,np.pi/2,48)
        arc=[(-20.,0.)]+list(zip(1.4+1.7*np.sin(theta),1.7-1.7*np.cos(theta)))+[(3.1,9.)]
        sheet=np.array([(x,y,z) for y,z in arc for x in (-19.,19.)])
        panels=np.array([[k,k+1,k+3,k+2] for k in range(0,len(sheet)-2,2)])
        marine_set(cfg,floor,mats)
        mat=floor.data.materials[0]
        floor.hide_render=True
        m=mat.node_tree.nodes
        link=mat.node_tree.links.new
        normal=m.new('ShaderNodeSeparateXYZ')
        link(m.new('ShaderNodeNewGeometry').outputs['Normal'],normal.inputs[0])
        strength=m.new('ShaderNodeMapRange')
        strength.inputs['To Min'].default_value=1.24
        strength.inputs['To Max'].default_value=.27
        link(normal.outputs['Z'],strength.inputs['Value'])
        link(strength.outputs[0],m['Principled BSDF'].inputs['Emission Strength'])
        mesh('Cyclorama',sheet,panels,mat)
    mats['cfg']=cfg
    return sc,mats


def camera(cam,target,azimuth,elevation,width):
    a,b=radians(azimuth),radians(elevation)
    eye=Vector((sin(a)*cos(b),-cos(a)*cos(b),sin(b)))
    cam.location=Vector(target)+eye*(width*cam.data.lens/cam.data.sensor_width)
    aim(cam,target)
    cam.data.dof.focus_distance=width*cam.data.lens/cam.data.sensor_width-.024


def honey(sc,mats,data,i,u):
    objects=[]
    group=len(data)>1
    for j,(sim,static,surface) in enumerate(data):
        with np.load(sim/'frames'/f'{i:05d}.npz') as f:
            repeat=.126 if mats['macro'] else .100
            fabric=cloth(f,static,mats['cloth'][j],(.4/repeat,.18/repeat))
        shift=(j-1)*.246 if group else 0.
        fabric.location.y=shift
        objects.append(fabric)
        with np.load(surface/f'{i:05d}.npz') as f:
            if f['verts'].size:
                liquid=mesh('Honey',f['verts'],f['faces'],mats['liquid'])
                if mats['macro'] or group:
                    smooth_liquid_normals(liquid,f['verts'],f['faces'])
                liquid.location.y=shift
                objects.append(liquid)
    if group:
        sc.camera.data.lens=82.
        camera(sc.camera,(.021+.021*u,.021+.02*u,.14),47.-9*u,24.+5*u,1.088+.062*u)
    else:
        inlet=mats['cfg']
        wide=inlet.get('aspect',1)>1.1
        small=inlet.get('stream_radius',.016)<.011
        impact=min(1.,u/(.064 if inlet.get('speed',.5)>1. else .105))
        follow=1.-(1.-impact)**2
        if mats['macro']:
            target=(-.082+.031*follow+.023*u,0,.215-.019*u-.076*follow)
            width=.294+.118*u-.105*follow
        elif wide:
            target=(-.079+.031*u,0,.215-.029*u-.061*follow)
            width=.291+.153*u-.078*follow
        else:
            target=(-.079+.031*u,0,.215-.029*u-.074*follow)
            width=.291+.128*u-(.146 if small else .123)*follow
        if mats['macro']:
            if inlet.get('mu',.44)>.75:
                target=(-.082+.025*follow+.006*u,0,.215-.006*u-.076*follow)
                camera(sc.camera,target,21.-27*u,35.+21*u,width)
            else:
                camera(sc.camera,target,-21.-27*u,37.+15*u,width)
        else:
            camera(sc.camera,target,17.+26*u,28.+12*u,width)
    return objects


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--surface',type=Path)
    p.add_argument('--art',type=Path,required=True)
    p.add_argument('--lanes',type=Path,nargs=2)
    p.add_argument('--lane-surfaces',type=Path,nargs=2)
    p.add_argument('--honey-shot',choices=['chintz','stack'],default='chintz')
    p.add_argument('--boat-shot',choices=['track','tank'],default='track')
    p.add_argument('--boat-return',action='store_true',
                   help='Return to an elevated stern view at the end of the tracking shot')
    p.add_argument('--samples',type=Path)
    p.add_argument('--sample-scale',type=float,default=1.)
    p.add_argument('--radius-scale',type=float,default=1.)
    p.add_argument('--sand-shot',choices=['auto','flow','late','wide'],default='auto',
                   help='Follow the early or late jets, or use a wider view for side spills')
    p.add_argument('--sand-yaw',type=float,default=0.,help='Sand orbit offset in degrees')
    p.add_argument('--sand-width',type=float,default=1.,help='Multiply the sand camera field width')
    p.add_argument('--sand-shutter-ms',type=float,default=4.,help='Centred grain exposure in milliseconds')
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--spp',type=int,default=32)
    p.add_argument('--device',choices=['CPU','CUDA','OPTIX'],default='OPTIX')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--count',type=int,help='Stop before this global frame index')
    p.add_argument('--wait-seconds',type=float,default=0.,help='Timeout per unfinished simulation frame')
    p.add_argument('--frames',help='Comma-separated global indices')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.sand_width<=0 or args.sand_shutter_ms<0:
        p.error('Sand width must be positive and exposure must be nonnegative')
    cfg=json.loads((args.sim/'config.json').read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    data=[]
    sims=[args.sim]+(args.lanes or [])
    surfaces=[args.surface]+(args.lane_surfaces or [])
    if len(sims)!=len(surfaces) or (cfg['case']!='sand' and not args.surface):
        p.error('Provide a surface directory for each fluid simulation')
    for sim,surface in zip(sims,surfaces):
        with np.load(sim/'static.npz') as f:
            data.append((sim,dict(f),surface))
    sc,mats=studio(args,cfg)
    frames=list(map(int,args.frames.split(','))) if args.frames else range(args.start,args.count or cfg['frames'],args.step)
    hashes=[Path(__file__)]+[s/'config.json' for s in sims]+[s/'surface.json' for s in surfaces if s]
    hashes.extend(s/'static.npz' for s in sims)
    if cfg['case']=='sand':
        if not args.samples:
            p.error("Supply the optical grain cache prepared with sand_samples.py")
        code=Path(__file__).with_name('sand_samples.py')
        cache=args.samples/'samples.json'
        summary=json.loads(cache.read_text())
        if summary['sim'] != str(args.sim.resolve()) or summary['code'] != hashlib.sha256(code.read_bytes()).hexdigest():
            p.error("Optical grain cache disagrees with simulation or sampler")
        hashes.extend([code,cache,args.art/'tartan.png'])
    elif cfg['case']=='honey' and not args.lanes:
        hashes.append(args.art/'chintz.png')
        if mats['macro']:
            hashes.append(args.art/'silk.png')
    meta=dict(settings=vars(args),blender=bpy.app.version_string,
              sha256={str(s):hashlib.sha256(s.read_bytes()).hexdigest() for s in hashes})
    (args.out/f'render_{frames[0]:04d}.json').write_text(json.dumps(meta,default=str,indent=2))
    for i in frames:
        dest=args.out/f'{i:04d}.png'
        if dest.exists():
            continue
        t0=time.perf_counter()
        inputs=[s/'frames'/f'{i:05d}.npz' for s in sims]+[s/f'{i:05d}.npz' for s in surfaces if s]
        if args.samples:
            inputs.append(args.samples/f'{i:05d}.npz')
        while not all(f.is_file() for f in inputs) and time.perf_counter()-t0<args.wait_seconds:
            time.sleep(.5)
        phase=i/max(1,cfg.get('timeline_frames',cfg['frames'])-1)
        u=phase**2*(3.-2.*phase)
        objects={'sand':sand,'honey':honey,'boat':boat}[cfg['case']](sc,mats,data,i,u)
        print('BUILD',time.perf_counter()-t0,flush=True)
        tmp=dest.with_suffix('.tmp.png')
        sc.render.filepath=str(tmp.resolve())
        bpy.ops.render.render(write_still=True)
        tmp.replace(dest)
        for ob in objects:
            bpy.data.meshes.remove(ob.data,do_unlink=True)
        print(f'{dest} in {time.perf_counter()-t0:.3f}s',flush=True)


if __name__=='__main__':
    main()

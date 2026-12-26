"""Elastic fitting on guided meridians, millimetres and seconds. CUDA only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

SCENES = ("casefit", "earbud", "oring")
DEVICE = "cuda:0"
FRAMES = 144
FPS = 24
SUB = 24
SWEEPS = 9


@wp.kernel
def predict(x: wp.array(dtype=wp.vec3), last: wp.array(dtype=wp.vec3),
            damping: float):
    i = wp.tid()
    p = x[i]
    x[i] = p + damping * (p - last[i])
    last[i] = p


@wp.kernel
def project_edges(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
                  links: wp.array(dtype=wp.vec2i), axial: float, shear: float):
    # Disjoint endpoints per launch. The second term resists rotation in
    # the fixed guide frame (director stiffness of molded cross sections).
    e = links[wp.tid()]
    a = e[0]
    b = e[1]
    d = x[b] - x[a]
    r = rest[b] - rest[a]
    q = 0.5 * (axial * (wp.length(d) - wp.length(r)) * wp.normalize(d) + shear * (d - r))
    x[a] = x[a] + q
    x[b] = x[b] - q


@wp.kernel
def boundaries(x: wp.array(dtype=wp.vec3), last: wp.array(dtype=wp.vec3),
               rest: wp.array(dtype=wp.vec3), axis: wp.array(dtype=wp.vec3),
               origin: wp.array(dtype=wp.vec3), tool: wp.array(dtype=wp.vec3),
               outline: wp.array(dtype=wp.vec2), segments: int, mode: int,
               rows: int, skin: float, friction: float, step: wp.array(dtype=int),
               n: int, impulse: wp.array(dtype=float)):
    i = wp.tid()
    j = i % n
    u = axis[j]
    o = origin[j]
    k = step[0]
    if i >= n:
        k = int(0)
    drive = tool[k]
    p = x[i]
    r = wp.dot(p - o, u)
    z = p[2]
    # Tilted pressure plate, or annular sleeve with a finite inner edge.
    ceiling = drive[0] + drive[1] * p[0]
    load = float(0.0)
    if mode == 0:
        if j % rows == 0:
            r = wp.dot(rest[i] - o, u)
            z = drive[0] + drive[1] * rest[i][0]
    elif mode == 1:
        load = wp.max(0.0, z + skin - ceiling)
        z -= load
    else:
        dr = wp.min(0.0, r - drive[2])
        dz = wp.min(0.0, z - ceiling)
        gap = wp.sqrt(dr * dr + dz * dz)
        load = wp.max(0.0, skin - gap)
        if gap > 0.00001:
            r += dr * load / gap
            z += dz * load / gap
        else:
            z = ceiling - skin

    # Closest feature of a revolved/extruded polyline, ordered bottom up.
    pos = wp.vec2(r, z)
    best = float(1.0e8)
    delta = wp.vec2(0.0, 0.0)
    normal = wp.vec2(1.0, 0.0)
    for a in range(segments):
        edge = outline[a+1] - outline[a]
        d = pos - outline[a]
        v = d - edge * wp.clamp(wp.dot(d, edge) / wp.dot(edge, edge), 0.0, 1.0)
        ds = wp.dot(v, v)
        if ds < best:
            best = ds
            delta = v
            normal = wp.normalize(wp.vec2(edge[1], -edge[0]))
    dist = wp.sqrt(best)
    if wp.dot(delta, normal) < 0.0:
        dist = -dist
    if wp.abs(dist) > 0.00001:
        normal = delta / dist
    penetration = wp.max(0.0, skin - dist)
    if penetration > 0.0:
        prev = wp.vec2(wp.dot(last[i] - o, u), last[i][2])
        t = wp.vec2(-normal[1], normal[0])
        limit = friction * penetration
        slip = wp.clamp(wp.dot(pos - prev, t), -limit, limit)
        pos += normal * penetration - t * slip
        impulse[i] = impulse[i] + penetration
    x[i] = o + u * pos[0] + wp.vec3(0.0, 0.0, pos[1])


@wp.kernel
def advance(step: wp.array(dtype=int)):
    step[0] = step[0] + 1


def perimeter():
    # CCW rounded rectangle, half extents 76 and 36, radius 11.
    pts, normals = [], []
    for k, (sx, sy) in enumerate(((1,1), (-1,1), (-1,-1), (1,-1))):
        center = np.array([65*sx, 25*sy, 0.])
        for a in np.linspace(k*np.pi/2, (k+1)*np.pi/2, 12, endpoint=False):
            u = np.array([np.cos(a), np.sin(a), 0])
            pts.append(center + 11*u)
            normals.append(u)
        u = np.array([-np.sin(k*np.pi/2), np.cos(k*np.pi/2), 0])
        for s in np.linspace(0, 130 if k%2 == 0 else 50, 60 if k%2 == 0 else 24, endpoint=False):
            pts.append(center + 11*u + np.array([-u[1], u[0], 0])*s)
            normals.append(u)
    return np.array(pts), np.array(normals)


def smooth(s):
    a = np.clip(s, 0, 1)
    return a*a*(3-2*a)


def actuator(mode, t):
    if mode == 0:
        left = 12.0*(1-smooth((t-.02)/.57))
        right = 23.0*(1-smooth((t-.12)/.77))
        return [9.12+(left+right)*.5, (right-left)/152, 0.]
    if mode == 1:
        return [13.05-6.04*smooth((t-.03)/.73)+5.7*smooth((t-.8)/.2),
                .055*np.sin(np.pi*smooth(t/.72)), 0.]
    return [17.2-15.25*smooth((t-.015)/.79)+8.2*smooth((t-.84)/.16),
            .034*np.sin(np.pi*smooth(t/.8)), 11.82]


def model(mode):
    if mode == 0:
        o, u = perimeter()
        # Back attachment, shoulder, sidewall and return lip.
        section = [(-3.65,9.12),(-2.1,9.12),(-.8,8.96),(.38,8.32),(.78,7.45),
                   (.78,6.1),(.78,4.7),(.78,3.3),(.78,1.95),(.77,.66),
                   (.59,-.36),(.02,-1.0),(-.88,-1.14),(-1.86,-1.09)]
        rigid = [(-15,0),(-.95,0),(-.38,.18),(-.08,.55),(0,.98),(0,6.58),
                 (-.19,7.02),(-.75,7.52),(-1.68,7.96),(-3.45,8.2),(-15,8.2)]
        skin = .89
    else:
        a = np.arange(96)*2*np.pi/96
        u = np.column_stack([np.cos(a),np.sin(a),np.zeros_like(a)])
        o = np.zeros_like(u)
        if mode == 1:
            # One continuous molded section, from aperture through crown to skirt.
            section = [(2.43,.42),(2.49,.84),(2.64,1.35),(2.69,1.9),(2.78,2.48),
                       (3.17,2.97),(3.31,3.58),(3.25,4.16),(2.92,4.78),(2.72,5.32),
                       (2.69,5.92),(2.85,6.44),(3.29,6.72),(3.88,6.59),(4.47,6.17),
                       (5.04,5.54),(5.48,4.77),(5.80,3.94),(6.00,3.06),
                       (6.07,2.17),(6.08,1.42),(6.03,.97)]
            rigid = [(2.48,-3),(2.48,2.53),(2.56,2.71),(3.14,3.0),
                     (3.24,3.18),(3.24,3.74),(3.14,3.97),(2.46,4.83),
                     (2.05,5.02),(1.82,5.02)]
            skin = .32
        else:
            section = [(10.37,15.12)]
            rigid = [(11.6,-10),(11.6,-1.6),(11.45,-1.39),(9.45,-1.12),
                     (9.2,-.86),(9.2,2.34),(9.45,2.62),(11.45,2.94),
                     (11.6,3.16),(11.6,9.3),(11.45,9.84),(7.47,18.45),
                     (7.05,18.85),(6.68,18.94)]
            skin = 1.75
    section = np.asarray(section)
    rest = o[:,None] + u[:,None] * section[None,:,0,None]
    rest[:,:,2] = section[:,1]
    initial = rest.copy()
    if mode == 0:
        z, tilt, _ = actuator(mode,0)
        initial[:,:,2] += z-9.12 + tilt*initial[:,:,0]
    if mode == 1:
        initial[:,:,2] += 5.87
    return o,u,rest,initial,np.asarray(rigid),skin


def graph_edges(mode, m, rows):
    # Both replicas share the same coloring. Half-turn links transmit
    # circumferential tension on the curved guide without long-wave locking.
    g = np.arange(m*rows).reshape(m, rows)
    groups = []
    def add(a,b,k,s):
        edge = np.stack((a.ravel(),b.ravel()),axis=1)
        assert len(np.unique(edge)) == edge.size
        pairs = np.concatenate((edge,edge+m*rows)).astype('i')
        groups.append((wp.array(pairs,dtype=wp.vec2i),k,s))
    for c in (0,1):
        add(g[c::2],np.roll(g,-1,axis=0)[c::2],.64,.09)
        if rows > 1:
            add(g[:,c:-1:2],g[:,c+1::2],.54,.42)
    if rows > 1:
        for c in (0,1):
            mask = np.arange(rows-2)//2%2 == c
            add(g[:,:-2][:,mask],g[:,2:][:,mask],.20,.32)
    if mode == 0:
        for c in (0,1):
            mask = np.arange(m)//6%2 == c
            add(g[mask],np.roll(g,-6,axis=0)[mask],.31,.14)
    else:
        add(g[:m//2],g[m//2:],.066 if mode==1 else .033,0.)
    return groups


def main(scene, out):
    mode = SCENES.index(scene)
    wp.config.kernel_cache_dir = str(out/'warp_cache')
    wp.config.enable_backward = False
    wp.init()
    wp.set_device("cuda:0")
    o,u,rest,start,rigid,skin = model(mode)
    m,rows,_ = start.shape
    n = m*rows
    def vectors(a):
        return wp.array(a.astype('f').reshape(-1,3),dtype=wp.vec3)
    x,last = [vectors(np.tile(start,(2,1,1))) for _ in range(2)]
    ref = vectors(np.tile(rest,(2,1,1)))
    axis,origin = [vectors(np.repeat(a,rows,0)) for a in (u,o)]
    profile = wp.array(rigid.astype('f'),dtype=wp.vec2)
    edges = graph_edges(mode,m,rows)
    step = wp.zeros(1,dtype=int)
    impulse = wp.zeros(n*2,dtype=float)
    schedule = np.array([actuator(mode,max(0,s/SUB-1)/(FRAMES-1))
                         for s in range(FRAMES*SUB)],dtype='f')
    tool = vectors(schedule)
    mu = [.085,.145,.13][mode]
    wp.load_module(device=DEVICE)
    with wp.ScopedCapture() as cap:
        wp.launch(predict,dim=2*n,inputs=[x,last,.83],device="cuda:0")
        for _ in range(SWEEPS):
            for e,k,s in edges:
                wp.launch(project_edges,dim=len(e),inputs=[x,ref,e,k,s],device="cuda:0")
            wp.launch(boundaries,dim=2*n,inputs=[x,last,ref,axis,origin,tool,profile,len(rigid)-1,
                      mode,rows,skin,mu,step,n,impulse],device="cuda:0")
        wp.launch(advance,dim=1,inputs=[step],device="cuda:0")
    motion,control,loads = [],[],[]
    for frame in range(FRAMES):
        impulse.zero_()
        for _ in range(SUB):
            wp.capture_launch(cap.graph)
        pair = x.numpy().reshape(2,m,rows,3)
        if not np.isfinite(pair).all() or abs(pair).max()>200:
            raise FloatingPointError(frame)
        motion.append(pair[0].copy())
        control.append(pair[1,:,:,2].mean().item())
        loads.append(impulse.numpy()[:n].sum().item())
        if frame%12 == 0 or frame==143:
            print(frame, pair[0,:,:,2].mean(),control[-1],loads[-1],flush=True)
    xyz = np.asarray(motion)
    drive = schedule[SUB-1::SUB]
    np.savez(out/'state.npz',xyz=xyz,drive=drive,rest=rest,profile=rigid,
             origin=o,axis=u,skin=skin,control=control,contact=loads)
    wall = [rows-1,0,0][mode]
    offset = ((xyz[:,:,wall]-o)*u).sum(-1)
    def length(p):
        return np.linalg.norm(p-np.roll(p,1,axis=-2),axis=-1).sum(-1)
    hoop = 100*(length(xyz[:,:,wall])/length(rest[:,wall])-1)
    z = xyz[:,:,wall,2].mean(1)
    drop = xyz[0,:,:,2].mean().item()-xyz[-1,:,:,2].mean().item()
    travel = max(abs(np.asarray(control)-control[0]))
    checks = dict(finite=True,mean_travel_mm=drop,unloaded_drift_mm=float(travel),
                  driven_exceeds_control=bool(drop>travel+1),peak_hoop_pct=float(hoop.max()),
                  release_pct_points=float(hoop.max()-hoop[-1]),
                  contact_detected=bool(max(loads)>0),final_edge_z_mm=float(z[-1]),
                  final_offset_mm=float(offset[-1].mean()))
    def trace(label, unit, value):
        return dict(label=label,unit=unit,values=np.asarray(value).tolist())
    traces = [trace('Hoop strain','%',hoop),trace('Edge height','mm',z),
              trace(['Lip reach','Bore diameter','Inner diameter'][mode],'mm',
                    -offset.mean(1) if mode==0 else 2*(offset.mean(1)-skin))]
    meta = dict(scene=scene,frames=FRAMES,fps=FPS,seed=319,substeps=SUB,sweeps=SWEEPS,
                device=DEVICE,warp=wp.__version__,warp_version=wp.__version__,
                solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                checks=checks,traces=traces,friction=mu,grid=[m,rows],
                limitations="Damped guided PBD with fixed angular/material sectors, effective shear and chord springs, rigid fixtures, no gravity, self-contact or calibrated loads. Constant section thickness. Reinforced phone back is a driven boundary.")
    (out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(checks,flush=True)


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]))

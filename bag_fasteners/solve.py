"""GPU dynamics for three small packaging mechanisms. Coordinates in mm and s."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

SCENES = ('ziplock', 'zipper', 'snack')
SEED = 7481
FRAMES = 144
SUB = 24
SWEEPS = 12


@wp.kernel
def predict(x: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3),
            vel: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
            inv: wp.array(dtype=float), tool: wp.array(dtype=wp.vec3),
            mode: int, h: float):
    i = wp.tid()
    p = x[i]
    prev[i] = p
    r = rest[i]
    if inv[i] > 0.0:
        p += vel[i] * (h * (1.0 - 42.0*h)) - wp.vec3(0.0, 0.0, 9810.0*h*h)
    elif mode == 2 and r[1] <= 0.0 and i < 305:
        # Rigid tab clamped in a swivelling pair of jaws.
        d = r - wp.vec3(-58.0, -8.0, 1.0)
        a = tool[1][0]
        p = tool[0] + wp.vec3(d[0]*wp.cos(a)-d[1]*wp.sin(a),
                              d[0]*wp.sin(a)+d[1]*wp.cos(a), d[2])
    x[i] = p


@wp.kernel
def project(x: wp.array(dtype=wp.vec3), inv: wp.array(dtype=float),
            pairs: wp.array(dtype=wp.vec2i), lengths: wp.array(dtype=float), k: float):
    t = wp.tid()
    i = pairs[t][0]
    j = pairs[t][1]
    d = x[j]-x[i]
    corr = wp.normalize(d) * (k*(wp.length(d)-lengths[t])/wp.max(inv[i]+inv[j], 1.0))
    x[i] += corr * inv[i]
    x[j] -= corr * inv[j]


@wp.kernel
def flex(x: wp.array(dtype=wp.vec3), inv: wp.array(dtype=float),
         triples: wp.array(dtype=wp.vec3i), k: float):
    t = wp.tid()
    i = triples[t][0]
    j = triples[t][1]
    l = triples[t][2]
    d = x[i]+x[l]-2.0*x[j]
    w = inv[i]+4.0*inv[j]+inv[l]
    corr = d*(k/wp.max(w,1.0))
    x[i] -= corr * inv[i]
    x[j] += corr * (2.0*inv[j])
    x[l] -= corr * inv[l]


@wp.kernel
def closure(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
            prev: wp.array(dtype=wp.vec3),
            inv: wp.array(dtype=float), tool: wp.array(dtype=wp.vec3),
            support: wp.array(dtype=float), opening: wp.array(dtype=float)):
    i = wp.tid()
    if inv[i] > 0.0:
        p = x[i]
        r = rest[i]
        # Vacuum shoe grips only the near flange.
        if wp.abs(r[0]) <= 12.5 and r[1] <= -5.0 and tool[1][1] > 0.0:
            p += (r+tool[0]-p)*0.87
        if r[1] == 0.0:
            # R = 1.05 bead against .48 round lips, effective radial spring.
            # At each height the compliant throat must clear the bead.
            dz = p[2]-4.17
            span = wp.sqrt(wp.max(0.0, 1.53*1.53-dz*dz))
            slip = wp.clamp(p[1], -0.18, 0.18)
            push = wp.max(0.0, span-1.25+wp.abs(slip))
            p[2] += 0.67*push*dz/wp.max(0.55,span)
            p[1] *= 0.33
            p[0] += 0.06*(r[0]-p[0])
            p[2] = wp.max(3.2,p[2])
            # Short-range tack after the head has cleared both lips.
            if p[2] < 3.49:
                p[2] -= 0.16*(p[2]-3.2)
            # A return barb bears on the outside shoulder on re-entry.
            # Project onto the outer branch first, then resolve the opposing
            # wheel. Their interference dilates the compliant throat below.
            if prev[i][2] >= 4.17:
                seat = 4.17+wp.sqrt(2.3409-1.25*1.25)
                p[2] = wp.max(p[2],seat)
        # Roller cylinder, axis along the seal's transverse direction.
        if wp.abs(p[1]) < 5.1:
            radial = wp.vec3(p[0]-tool[1][0],0.0,p[2]-14.12)
            p += wp.normalize(radial)*wp.max(0.0,11.0-wp.length(radial))
        p[2] = wp.max(p[2],support[i])
        if r[1] == 0.0:
            dz2 = p[2]-4.17
            opening[int(i/49)] = wp.max(1.25,wp.sqrt(wp.max(0.0,2.3409-dz2*dz2))+wp.abs(p[1]))
        x[i] = p


@wp.kernel
def head_contact(x: wp.array(dtype=wp.vec3), n: int, phase: int):
    # Consecutive teeth are on opposite strips. Side compression of the two
    # rounded heads is largest at the cam crest, then forces them over centre.
    t = 2*wp.tid()+phase
    i = t*5 + (t%2)*n
    j = (t+1)*5 + ((t+1)%2)*n
    a = x[i]
    b = x[j]
    s = float(1.0)
    if phase == 1:
        s = -1.0
    y = s*(a[1]-b[1])-8.5
    dx = b[0]-a[0]
    if wp.abs(y) < 1.14 and wp.abs(a[2]-b[2]) < 2.8:
        slope = y/1.14
        overlap = wp.max(0.0,3.52-0.64*slope*slope-dx)
        d = wp.vec3(-0.13*overlap,0.35*overlap*s*slope,0.0)
        x[i] += d
        x[j] -= d


@wp.kernel
def guide(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
          tool: wp.array(dtype=wp.vec3), n: int):
    i = wp.tid()
    p = x[i]
    r = rest[i]
    s = float(1.0)
    if i >= n:
        s = -1.0
    u = p[0]-tool[0][0]
    # Y guide. The splitter bears on tooth tips, the outer rails on heels.
    # The free strips outside its two mouths have no imposed centreline.
    if i%5 == 0:
        y = s*p[1]
        y = wp.max(3.65,y)
        if u >= -14.0 and u <= 14.0:
            if u < 0.0:
                y = wp.max(y, 5.42-u*0.31)
            y = wp.min(y, 3.69+wp.max(0.0,7.0-u)*0.305)
        p[1] = s*y
    if r[0] < -108.0:
        p[1] += 0.35*(r[1]-p[1])
    if r[0] > 108.0:
        p += 0.62*(r-p)
    # Registration of opposing tracks by the feed bed.
    p[0] += 0.007*(r[0]-p[0])
    lift = wp.clamp((19.0-wp.abs(u))*0.24,0.0,1.0)
    p[2] = wp.max(p[2],1.55+lift)
    if i%5 == 0 and wp.abs(u)<14.0:
        p[2] = wp.min(p[2],2.66)
    x[i] = p


@wp.kernel
def envelope(x: wp.array(dtype=wp.vec3), inv: wp.array(dtype=float),
             support: wp.array(dtype=float), preferred: wp.array(dtype=float)):
    i = wp.tid()
    if inv[i] > 0.0:
        p = x[i]
        if i >= 305:
            # Distributed normal compliance of a packed bed of crisps.
            p[2] += 0.0017*wp.max(0.0,preferred[i]-p[2])
        else:
            # In-plane end stop at the cut face of the supported bottom web.
            # The free strip cannot skid under the remaining laminate.
            p[1] = wp.min(p[1],0.0)
        p[2] = wp.max(p[2],support[i])
        x[i] = p


@wp.kernel
def tear(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
         inv: wp.array(dtype=float), damage: wp.array(dtype=float),
         threshold: wp.array(dtype=float), peak: wp.array(dtype=float)):
    t = wp.tid()
    i = 5*t+4
    j = 305+35*t
    base = rest[i]
    a = x[i]-base
    b = x[j]-base
    # The welded strip joins both the registered underside and the upper
    # film. Mixed tensile/shear opening with irreversible linear softening.
    # Damage is driven by strain of the scored tab relative to the
    # fixed lower seam. The top film bears mainly on the backing.
    delta = wp.sqrt(a[0]*a[0]+a[1]*a[1]+1.15*a[2]*a[2])
    ratio = delta/threshold[t]
    peak[t] = wp.max(peak[t],ratio)
    if ratio > 1.0:
        damage[t] = wp.max(damage[t],wp.min(1.0,2.25*(ratio-1.0)/ratio))
    intact = 1.0-damage[t]
    x[i] -= inv[i]*intact*(0.48*a+0.043*(a-b))
    x[j] -= inv[j]*intact*(0.56*b+0.043*(b-a))


@wp.kernel
def finish(x: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3),
           vel: wp.array(dtype=wp.vec3), h: float):
    i = wp.tid()
    v = (x[i]-prev[i])/h
    vel[i] = v*wp.min(1.0,1200.0/wp.max(1.0,wp.length(v)))


def ramp(a):
    u = np.clip(a, 0., 1.)
    return u*u*(3.-2.*u)


def command(mode, frame):
    if mode == 0:
        lift = ramp((frame-6)/40)-.50*ramp((frame-49)/14)
        return [[0, 3*lift, 30*lift+156*ramp((frame-63)/24)],
                [-97+194*ramp((frame-63)/76), float(frame < 63), 0]]
    if mode == 1:
        return [[-73+146*(ramp((frame-4)/63)-ramp((frame-75)/64)), 0, 0], [0, 0, 0]]
    a = ramp((frame-5)/125)
    return [[-58+79*a**1.38, -8-98*a-26*ramp((frame-72)/60), 1+27*ramp(2*a)+6*a],
            [1.24*ramp(2.5*a), 0, 0]]


def setup(mode):
    grids, masks, floors, cushions = [], [], [], []

    def add(x, y, z, pinned, floor, cushion=0):
        grids.append(np.stack([x, y, z], -1))
        masks.append((~pinned).astype('f').ravel())
        floors.append(np.broadcast_to(floor, x.shape).ravel())
        cushions.append(np.broadcast_to(cushion, x.shape).ravel())

    if mode == 0:
        x, y = np.mgrid[-80:80:65j, -10:110:49j]
        height = 17*ramp((73-abs(x))/21)*ramp((y-6)/27)*ramp((103-y)/26)
        z = 0.55+height+2.65*ramp((14-y)/10)
        z += .32*np.sin(x*.48+y*.17)*np.sin(y*.26)*ramp(y/10)*ramp(height/3)
        add(x, y, z, (abs(x)>=77.5)|(y>=107.5), z-.12)
    elif mode == 1:
        x, y = np.mgrid[-108.8:108.8:69j, 0:16:5j]
        # Arc length slack at the flared end.
        root = 3.65+17*ramp((-x-66)/43)
        for sign in (1, -1):
            add(x, sign*(root+y), 1.55+x*0, x>200, 0)
    else:
        x, y = np.mgrid[-60:60:61j, -16:0:5j]
        add(x, y, 1+x*0, x<=-56, .96)
        x, y = np.mgrid[-60:60:61j, 0:136:35j]
        profile = 26*ramp((56-abs(x))/21)*ramp((127-y)/32)
        z = 1+profile*ramp(y/37)
        z += .48*np.sin(.4*x+.13*y)*np.sin(.35*y)*ramp((z-1)/4)
        add(x, y, z, (abs(x)>=58)|(y>=132), np.maximum(.97,z-.38),
            1+profile*ramp((y+31)/45))
    return grids, np.concatenate(masks), np.concatenate(floors), np.concatenate(cushions)


def rules(grids, mode):
    bars, bends = [], []
    for di, dj in [(1,0),(0,1),(1,1),(1,-1)]:
        step = 2 if di*dj == 0 else 1
        for length in range(1,step+1):
            for color in range(length+1):
                offset, groups, sizes = 0, [], []
                for grid in grids:
                    m, n = grid.shape[:2]
                    i, j = np.indices((m,n))
                    valid = ((i+length*di<m)&(j+length*dj<n)&(j+length*dj>=0)
                             &((i if di else j)%(length+1)==color))
                    start = (i*n+j)[valid]
                    indices = np.stack([start+k*(di*n+dj) for k in range(length+1)],1)
                    groups.append(indices+offset)
                    if length == 1:
                        if mode == 1:
                            sizes.append(np.full(len(start),np.hypot(3.2*di,4*dj)))
                        else:
                            pts = grid.reshape(-1,3)[indices]
                            sizes.append(np.linalg.norm(pts[:,1]-pts[:,0],axis=1))
                    offset += m*n
                indices = np.concatenate(groups).astype('i')
                if length == 1:
                    stiffness = (.19 if mode == 1 else .46) if di*dj else .93
                    bars.append((wp.array(indices,dtype=wp.vec2i),
                                 wp.array(np.concatenate(sizes).astype('f'),dtype=float),stiffness))
                else:
                    bends.append(wp.array(indices,dtype=wp.vec3i))
    return bars,bends


def simulate(mode, unloaded):
    grids, inv, floor, preferred = setup(mode)
    initial = np.concatenate([g.reshape(-1,3) for g in grids]).astype('f')
    count = len(initial)
    n = len(grids[0])
    scalar = lambda a: wp.array(np.asarray(a, dtype='f'), dtype=float)
    rest = wp.array(initial,dtype=wp.vec3)
    x = wp.clone(rest)
    prev = wp.clone(rest)
    vel = wp.zeros(count,dtype=wp.vec3)
    mass, support, cushion = map(scalar,(inv,floor,preferred))
    tool = wp.array(np.array(command(mode,0),dtype='f'),dtype=wp.vec3)
    damage = scalar((np.arange(n)<3).astype(float) if mode==2 else np.zeros(n))
    peak = wp.zeros(n,dtype=float)
    gap = scalar(np.full(n,1.25))
    threshold = scalar(np.random.default_rng(SEED).uniform(.205,.245,n))
    bars,bends = rules(grids,mode)
    h = 1./(24*SUB)

    def launch(kernel, size, *args):
        wp.launch(kernel, dim=size, inputs=list(args), device="cuda:0")

    wp.load_module(device="cuda:0")
    with wp.ScopedCapture(device="cuda:0") as captured:
        launch(predict,count,x,prev,vel,rest,mass,tool,mode,h)
        for _ in range(SWEEPS):
            for group in bends:
                launch(flex,len(group),x,mass,group,(.21,.51,.16)[mode])
            for group, lengths, k in bars:
                launch(project,len(group),x,mass,group,lengths,k)
            if mode == 0:
                launch(closure,count,x,rest,prev,mass,tool,support,gap)
            elif mode == 1:
                for phase in (0,1):
                    launch(head_contact,n//2,x,n*5,phase)
                launch(guide,count,x,rest,tool,n*5)
            else:
                launch(envelope,count,x,mass,support,cushion)
                launch(tear,n,x,rest,mass,damage,threshold,peak)
        launch(finish,count,x,prev,vel,h)

    data = {key:[] for key in ('xyz','drive','damage','throat','peak')}
    for f in range(-6, FRAMES):
        for step in range(SUB):
            time = 0 if unloaded else max(0,f-1+(step+1)/SUB)
            drive = np.array(command(mode,time),dtype='f')
            tool.assign(drive)
            wp.capture_launch(captured.graph)
        if f < 0:
            continue
        for key,a in zip(data,(x.numpy(),drive,damage.numpy(),gap.numpy(),peak.numpy())):
            if not np.isfinite(a).all():
                raise FloatingPointError((key,f))
            data[key].append(a.copy())
        if f%12==0 or f==143:
            p = data['xyz'][-1]
            if abs(p).max()>500:
                raise ValueError('unbounded displacement')
            if not unloaded:
                print(f,'range',p.min(0).round(2),p.max(0).round(2),
                      'broken',int((data['damage'][-1]>=1).sum()),flush=True)
    return {key:np.asarray(items) for key,items in data.items()}


def traces(mode,data):
    p = data['xyz']
    if mode == 0:
        rail = p[:,4::49]
        height = rail[:,:,2]-3.2
        return [('Engaged seal','%',100*(height<.97).mean(1)),
                ('Peak rail lift','mm',height.max(1)),
                ('Throat dilation','mm',2*(data['throat'].max(1)-1.25))]
    if mode == 1:
        teeth = p.reshape(FRAMES,2,69,5,3)[:,np.arange(69)%2,np.arange(69),0]
        span = np.abs(np.diff(teeth[:,:,1],axis=1))
        return [('Meshed pairs','pairs',(span<8.5).sum(1)),
                ('Mean track gap','mm',span.mean(1)-7.3),
                ('Tooth lift','mm',teeth[:,:,2].max(1)-1.55)]
    return [('Broken ligaments','sites',(data['damage']>=1).sum(1)),
            ('Mouth height','mm',p[:,305::35,2].mean(1)-1),
            ('Tab lift','mm',p[:,7,2]-1)]


def main(scene,out):
    wp.config.kernel_cache_dir=str(out/'warp_cache')
    wp.config.enable_backward=False
    wp.init()
    wp.set_device("cuda:0")
    mode = SCENES.index(scene)
    data = simulate(mode,False)
    control = simulate(mode,True)
    measures = traces(mode,data)
    baseline = traces(mode,control)
    a = measures[0][2]
    b = baseline[0][2]
    checks = dict(finite=True,unloaded_change=float(np.ptp(b)),
                  response=float(np.ptp(a)),control_separation=float(abs(a-b).max()),
                  max_displacement_mm=float(np.linalg.norm(data['xyz']-data['xyz'][0],axis=-1).max()))
    if mode == 0:
        checks.update(reclosed_percent=float(a[-1]),min_engaged_percent=float(a.min()),
                      max_open_mm=float(measures[1][2].max()),prepress_percent=float(a[72]))
    if mode == 1:
        p = data['xyz'].reshape(FRAMES,2,69,5,3)[:,np.arange(69)%2,np.arange(69),0]
        checks.update(min_pitch_mm=float(np.diff(p[:,:,0],axis=1).min()),
                      remeshed_pairs=int(a[-1]-a.min()))
    if mode == 2:
        checks.update(irreversible=bool(np.all(np.diff(data['damage'],axis=0)>=0)),
                      starter_sites=int(a[0]),end_sites=int(a[-1]),
                      final_mouth_mm=float(measures[1][2][-1]),largest_step=int(np.diff(a).max()))
    limits = ('Effective PBD compliance and damping, prescribed rigid drivers, no general self collision. '+
              ('Vacuum-supported bottom and fixed fill envelope. Quasistatic radial lip compliance, registered bead.',
               'Segmented polymer tapes on a feed bed. Reduced compliant head cams, fixed tooth orientation, no yarns.',
               'Scored tear path, single fused header layer, fixed lower laminate and compliant contents envelope.')[mode])
    info = dict(scene=scene, frames=FRAMES, fps=24, seed=SEED, substeps=SUB, sweeps=SWEEPS,
                device='cuda:0', warp=wp.__version__, warp_version=wp.__version__,
                solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                checks=checks, limitations=limits,
                traces=[dict(label=l,unit=u,values=v.tolist()) for l,u,v in measures],
                stationary_control=dict(label=baseline[0][0],unit=baseline[0][1],values=b.tolist()))
    print(checks,flush=True)
    np.savez(out/'state.npz',**data)
    (out/'metrics.json').write_text(json.dumps(info,indent=2,allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]))

"""Office mechanics. Geometry in mm, forces in N, time in seconds."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp
from scipy import ndimage

DEVICE = "cuda:0"
FRAMES = 144
SEED = 7241
wp.config.enable_backward = False


def launch(kernel, size, *args):
    wp.launch(kernel, dim=size, inputs=list(args), device="cuda:0")


def ramp(t, a, b):
    u = max(0., min(1., (t-a)/(b-a)))
    return u*u*(3.-2.*u)


def trace(name, unit, values):
    return dict(label=name, unit=unit, values=np.asarray(values, dtype=float).tolist())


@wp.func
def normal2(d: wp.vec2):
    return wp.vec2(-d[1], d[0])


@wp.kernel
def clinch(q: wp.array(dtype=wp.vec2), vel: wp.array(dtype=wp.vec2),
           old: wp.array(dtype=wp.vec2), plastic: wp.array(dtype=float),
           actuator: wp.array(dtype=float), yielding: float):
    # Two independent planar bending chains in mirror-local coordinates.
    start = wp.tid()*17
    blade = actuator[0]
    for j in range(17):
        i = start+j
        old[i] = q[i]
        q[i] = q[i]+vel[i]*0.78
    # Captive crown in the magazine, one-sided ram and punched-paper lock.
    crown = wp.max(1.81, wp.min(old[start][1], blade))
    q[start] = wp.vec2(0., crown)
    q[start+1] = wp.vec2(0., crown-0.375)
    for sweep in range(28):
        for j in range(1,16):
            i = start+j
            a = q[i]-q[i-1]
            b = q[i+1]-q[i]
            angle = wp.atan2(wp.dot(normal2(a),b),wp.dot(a,b))
            ga = normal2(a)/wp.max(0.04,wp.dot(a,a))
            gb = normal2(b)/wp.max(0.04,wp.dot(b,b))
            g = ga+gb
            lam = 0.29*(angle-plastic[i])/(wp.dot(ga,ga)+wp.dot(g,g)+wp.dot(gb,gb))
            if j>2:
                q[i-1] = q[i-1]-ga*lam
            if j>1:
                q[i] = q[i]+g*lam
            q[i+1] = q[i+1]-gb*lam
        for j in range(2,17):
            i = start+j
            d = q[i]-q[i-1]
            fix = (wp.length(d)-0.375)*wp.normalize(d)
            if j>2:
                q[i-1] = q[i-1]+0.5*fix
                fix = 0.5*fix
            q[i] = q[i]-fix
        for j in range(2,17):
            i = start+j
            u = wp.max(0.,q[i][0])
            z = q[i][1]
            # Radius-offset polished die. Project along its upward normal.
            s = u-2.07
            floor_z = wp.min(-0.16, -0.79+0.186*s*s)
            slope = float(0.)
            if u<2.07 or floor_z< -0.16:
                floor_z = -0.79+0.186*s*s
                slope = 0.372*s
            penetration = wp.max(0.,floor_z-z)/(1.+slope*slope)
            z += penetration
            u -= slope*penetration
            if z>0.12:
                u = 0.
            if u>0.46:
                z = wp.min(-0.16,z)
            q[i] = wp.vec2(wp.max(0.,u),z)
    for j in range(1,16):
        i = start+j
        a = q[i]-q[i-1]
        b = q[i+1]-q[i]
        angle = wp.atan2(wp.dot(normal2(a),b),wp.dot(a,b))
        error = angle-plastic[i]
        plastic[i] = plastic[i]+yielding*(error-wp.clamp(error,-0.065,0.065))
    for j in range(17):
        i = start+j
        vel[i] = q[i]-old[i]


def staple_run(yielding, steps):
    initial = np.column_stack((np.zeros(17), 13.5-.375*np.arange(17)))
    pos = wp.array(np.tile(initial,(2,1)).astype('f'), dtype=wp.vec2)
    vel, old = wp.zeros_like(pos), wp.empty_like(pos)
    rest = wp.zeros(34, dtype=float)
    drive = wp.zeros(1, dtype=float)
    result = []
    for f in range(FRAMES):
        for k in range(steps):
            t = f+(k+1)/steps-1
            jaw = ramp(t,11,49)-ramp(t,110,135)
            stroke = ramp(t,49,94)-ramp(t,98,110)
            h = 13.5-5.5*jaw-6.24*stroke
            drive.assign(np.array([h],dtype='f'))
            launch(clinch,2,pos,vel,old,rest,drive,yielding)
        result.append((pos.numpy().reshape(2,17,2).copy(),rest.numpy().reshape(2,17).copy(),h,jaw))
    return map(np.asarray,zip(*result))


def stapler():
    sub = 14
    p, memory, driver, jaw = staple_run(1.,sub)
    control, elastic, _, _ = staple_run(0.,sub)
    inward = p[:,:,-1,0].sum(1)
    turns = np.rad2deg(memory.sum(axis=2).mean(axis=1))
    strain = np.abs(np.linalg.norm(np.diff(p,axis=2),axis=-1)/.375-1)
    checks = dict(final_inward_mm=float(inward[-1]), plastic_deg=float(turns[-1]),
                  elastic_control_plastic_deg=float(np.abs(elastic).max()),
                  elastic_control_inward_mm=float(control[-1,:,-1,0].sum()),
                  max_segment_strain=float(strain.max()), tip_height_mm=float(p[-1,0,-1,1]))
    return dict(legs=p,plastic=memory,driver=driver,jaw=jaw), sub, checks, [
        trace("Crown height","mm",p[:,0,0,1]), trace("Total clinch","mm",inward),
        trace("Permanent turn","deg",turns)], (
        "Two planar discrete rods with angular plastic return and hard contact. "
        "Prescribed magazine and blade, ideal punched channels and crown retention. "
        "No fracture, feed train dynamics or force calibration. Damped position projections.")


def blank():
    # One continuous Gem blank. Signed side identifies the jaw at the edge.
    pts = []
    def line(a,b,n,side):
        pts.extend((*p,side) for p in np.linspace(a,b,n,endpoint=False))
    def arc(y,x,r,a,n,side):
        for u in np.linspace(a,a+np.pi,n,endpoint=False):
            pts.append((x+r*np.cos(u),y+r*np.sin(u),side))
    line((5,-5.65),(27,-5.65),14,-1)
    arc(0,27,5.65,-np.pi/2,11,-1)
    line((27,5.65),(0,5.65),17,-1)
    arc(1.25,0,4.4,np.pi/2,9,0)
    line((0,-3.15),(23,-3.15),15,1)
    arc(0,23,3.15,-np.pi/2,7,1)
    pts.extend((x,3.15,1) for x in np.linspace(23,5,13))
    return np.array(pts,dtype='f')


@wp.func
def curvature(z: wp.array(dtype=float), rest: wp.array(dtype=wp.vec3), i: int, n: int):
    value = float(0.)
    if i>0 and i<n-1:
        value = (z[i-1]-2.*z[i]+z[i+1])-0.028*(rest[i-1][0]*rest[i-1][2]-2.*rest[i][0]*rest[i][2]+rest[i+1][0]*rest[i+1][2])
    return value


@wp.kernel
def spring(rest: wp.array(dtype=wp.vec3), z: wp.array(dtype=float), next_z: wp.array(dtype=float),
           vel: wp.array(dtype=float), normal: wp.array(dtype=float), card: wp.array(dtype=float),
           drive: wp.array(dtype=float), n: int):
    i = wp.tid()
    p = rest[i]
    # Transverse Euler-Bernoulli rod, lumped inertia, damped central differences.
    force = 2.*curvature(z,rest,i,n)-curvature(z,rest,i-1,n)-curvature(z,rest,i+1,n)
    # Effective torsional restraint from the two curved returns.
    for j in range(-1,2,2):
        if i+j>=0 and i+j<n:
            other = rest[i+j]
            force += 0.075*(z[i+j]-z[i]-0.028*(other[0]*other[2]-p[0]*p[2]))
    # Two reduced twist modes of the shared bight couple opposite bows.
    # Apply equal and opposite closing tractions to the two distal arcs.
    partner = int(-1)
    if i>=16 and i<=22:
        partner = i+50
    if i>=66 and i<=72:
        partner = i-50
    if partner>=0:
        ref = rest[partner]
        force -= 0.006*((z[i]-z[partner])-0.028*(p[0]*p[2]-ref[0]*ref[2]))
    trial = z[i]+vel[i]*0.982+force*0.105
    penetration = float(0.)
    if i>=45 and i<=47:
        trial = 0.
    else:
        # Rounded lead-in on both jaws, followed by the flat stack.
        x = p[0]+drive[0]-card[0]
        if x> -0.52 and p[2]!=0.:
            gap = 1.30
            if x<0.:
                gap = 0.78+wp.sqrt(wp.max(0.,0.2704-x*x))
            penetration = wp.max(0.,gap-p[2]*trial)
            trial += penetration*p[2]
    next_z[i] = trial
    vel[i] = trial-z[i]
    # Condensed jaw compliance includes bending and rotation of the bight.
    normal[i] = penetration*(55./0.105)


@wp.kernel
def drag(card: wp.array(dtype=float), normal: wp.array(dtype=float), drive: wp.array(dtype=float),
         n: int, dt: float, friction: float):
    # Sheet bundle against a unilateral registration stop and a drag pad.
    load = float(0.)
    for i in range(n):
        load += normal[i]
    v = card[1]*(1.-dt*9.)
    limit = friction*load*dt*125000.
    v += wp.clamp(drive[1]-v,-limit,limit)
    new_x = card[0]+v*dt
    if new_x>0.:
        new_x = 0.
        v = 0.
    card[0] = new_x
    card[1] = v
    card[2] += load


def clip_run(mu, sub):
    pts = blank()
    n = len(pts)
    rest = wp.array(pts,dtype=wp.vec3)
    a = wp.array(pts[:,0]*pts[:,2]*.028,dtype=float)
    b, vel, force = wp.zeros_like(a), wp.zeros_like(a), wp.zeros_like(a)
    card, drive = wp.zeros(3,dtype=float), wp.zeros(2,dtype=float)
    dt = 1/(24*sub)
    with wp.ScopedCapture() as graph:
        for src,dest in [(a,b),(b,a)]:
            launch(spring,n,rest,src,dest,vel,force,card,drive,n)
            launch(drag,1,card,force,drive,n,dt,mu)
    prev = -36.
    total = 0.
    data = []
    for f in range(FRAMES):
        for k in range(0,sub,2):
            t = f-1+(k+2)/sub
            x = -36.+32.*ramp(t,7,94)-8.*ramp(t,103,136)
            drive.assign(np.array([x,(x-prev)/(2*dt)],dtype='f'))
            wp.capture_launch(graph.graph)
            prev = x
        c = card.numpy()
        data.append((a.numpy().copy(), x, c[0], (float(c[2])-total)/sub))
        total = float(c[2])
    return map(np.asarray,zip(*data))


def paperclip():
    sub = 108
    z, slide, card, load = clip_run(.42,sub)
    _, _, free, _ = clip_run(0.,sub)
    pts = blank()
    opening = z[:,69]-z[:,19]
    checks = dict(card_pull_mm=float(-card[-1]), frictionless_pull_mm=float(-free[-1]),
                  peak_opening_mm=float(opening.max()), initial_opening_mm=float(opening[0]),
                  hold_load_N=float(load[99]), max_deflection_mm=float(abs(z).max()))
    return dict(blank=pts,z=z,slide=slide,card=card,load=load),sub,checks,[
        trace("Jaw spread","mm",opening),trace("Normal reaction","N",load),
        trace("Card travel","mm",-card)], (
        "Transverse small-deflection rod on a formed planar centerline. Uniform nominal pitch, "
        "mass scaling and a rigidly driven rear bend. Rounded-wire edge capture is sided, "
        "with a stop and lumped Coulomb slip for a rigid bundle. Effective reaction scale.")


def seal(n):
    """Carve a mountain sunrise and mirrored botanical border, in die coordinates."""
    y,x = np.mgrid[:n,:n].astype('f')
    x,y = ((a+.5)*40/n-20 for a in (x,y))
    r = np.hypot(x,y)
    phi = np.arctan2(y,x)
    border = (abs(r-19.12)<.30)|(abs(r-18.39)<.095)|(abs(r-15.14)<.19)
    phase = phi*32
    border |= (np.hypot(r-16.8, 1.03*np.sin(phase))<.39)
    border |= (np.abs(r-16.8-.84*np.sin(phase))<.135)
    border |= (np.abs(r-16.8+.84*np.sin(phase))<.135)
    a,b = x+3.2,y-6.6
    sun = np.hypot(a,b)
    sky = (sun<2.47)|(abs(sun-2.91)<.14)
    sky |= (sun>3.57)&(np.cos(37*np.arctan2(b,a))>.53)&(y>1.)
    ridge = np.interp(x,[-16,-12,-10,-8,-3,-1,0,4.4,8,9.5,12,16],
                       [0,3,2,4,1,3.8,3.3,8.1,3.4,4.1,1.3,0])
    ridge += .10*np.sin(4*x)+.06*np.sin(8*x)
    snow = ridge-.82-.65*np.cos(2.3*x)-.48*np.sin(5*x)
    rock = ((y<snow)|(y<ridge-.46)&(np.sin(5*x+3*y)>.32))
    rock &= ((np.cos(8*x-4*y)<.50)|(y<-.3)|(x>4.4))
    land = ((y>ridge+.59)&sky)|((y<ridge)&((y>ridge-.42)|rock))
    waterline = -2.65+.35*np.sin(.62*x)
    lake = np.sin(8.5*y+.25*np.sin(2.7*x))>.18+.56*np.cos(x*.91+y*2.6)
    lake &= abs(x+3.2+1.1*np.sin(7*y))>(.47-.08*y)
    land = np.where(y<waterline-.36,lake,land|(y<waterline+.28))
    for cx,base,h,w in [(-10,-8,14,3.1),(-6.8,-6,8,2.),(10,-9,14.7,3.2),
                         (6.8,-8,10,2.3),(3.8,-11,8,1.9),(-12,-8,10,2.5)]:
        u = (base+h-y)/h
        cone = (u>0)&(u<.91)&(abs(x-cx)<w*(.16+.94*u)-.64*((u*8)%1))
        land &= ~ndimage.binary_dilation(cone,iterations=4)
        land |= cone|((abs(x-cx)<.18)&(u>0)&(u<1.))
    land |= (y< -11.+.51*x+.5*np.cos(x))|(y< -13.-.55*x)
    return (border|((r<14.72)&land)).astype('f'), x,y


@wp.kernel
def rubber(face: wp.array(dtype=float), paper: wp.array(dtype=float),
           disp: wp.array(dtype=float), result: wp.array(dtype=float),
           vel: wp.array(dtype=float), ink: wp.array(dtype=float),
           pressure: wp.array(dtype=float), actuator: wp.array(dtype=float), n: int, dt: float):
    i = wp.tid()
    row = i/n
    col = i%n
    u = disp[i]
    lap = disp[wp.max(0,i-1)]+disp[wp.min(n*n-1,i+1)]+disp[wp.max(0,i-n)]+disp[wp.min(n*n-1,i+n)]-4.*u
    gap = actuator[0]+actuator[1]*((float(col)+0.5)*(40./float(n))-20.)+actuator[2]*((float(row)+0.5)*(40./float(n))-20.)
    # Kelvin-Voigt foundation with shear coupling and compressive hardening.
    free = u+0.61*vel[i]+0.105*lap-0.118*u*(1.+0.52*u*u)
    bound = paper[i]-gap-face[i]
    load = wp.max(0.,bound-free)
    next_u = free+load
    result[i] = next_u
    vel[i] = next_u-u
    p = load*(0.45/0.118)
    pressure[i] = p
    # Depletion of mobile ink into porous paper. Local wetting threshold.
    ink[i] += (1.-ink[i])*(1.-wp.exp(-dt*15.*wp.max(0.,p-0.023)))


def press_run(face,paper,sub,clearance):
    n = face.shape[0]
    def field(a):
        return wp.array(a.ravel().astype('f'),dtype=float)
    die, sheet = field(face), field(paper)
    a,b,v,color,pressure = [wp.zeros(n*n,dtype=float) for _ in range(5)]
    ctl = wp.zeros(3,dtype=float)
    with wp.ScopedCapture() as graph:
        for src,dest in [(a,b),(b,a)]:
            launch(rubber,n*n,die,sheet,src,dest,v,color,pressure,ctl,n,1/(24*sub))
    records = []
    for f in range(FRAMES):
        for k in range(0,sub,2):
            t = f-1+(k+2)/sub
            drop = ramp(t,5,56)
            lift = ramp(t,83,126)
            push = ramp(t,53,68)-ramp(t,74,88)
            h = 18.-17.68*drop-.88*push+34.*lift+clearance
            tilt = [.023-.036*ramp(t,50,81),.009-.012*ramp(t,55,88)]
            control = np.array([h,*tilt],dtype='f')
            ctl.assign(control)
            wp.capture_launch(graph.graph)
        if clearance>0:
            continue
        u = a.numpy().reshape(n,n)
        c = color.numpy().reshape(n,n)
        p = pressure.numpy().reshape(n,n)
        if not all(np.isfinite(t).all() for t in (u,c,p)):
            raise ValueError("non-finite die field")
        # Keep the continuous rubber backing on a coarser lattice for rendering.
        backing = u.reshape(n//8,8,n//8,8).mean((1,3))
        compressed = np.rint(np.clip(u*200.,-16.,239.)+16.).astype('uint8')
        records.append((control,backing,compressed,(255*c+.5).astype('uint8'),
                        float(p.sum())*(40/n)**2,float(u.max()),float(c.sum())*(40/n)**2))
    if clearance>0:
        return float(color.numpy().max())
    return map(np.asarray,zip(*records))


def stamp():
    n, sub = 512, 16
    mask,x,y = seal(n)
    rng = np.random.default_rng(SEED)
    def texture(s):
        t = ndimage.gaussian_filter(rng.normal(size=(n,n)),s)
        return t/t.std()
    paper = .027*texture(.48)+.017*texture((.9,3.7))+.011*texture(13)
    face = (1-mask)*1.12+.011*texture(1.1)+.005*np.sin(x*4.2+y)
    # Small engraver runout and open pores.
    face += np.maximum(texture(.64)-1.36,0.)**2*.115
    control,u,compression,ink,load,squeeze,area = press_run(face,paper,sub,0.)
    dry = press_run(face,paper,sub,2.)
    checks = dict(clearance_control_ink=dry, peak_load_N=float(load.max()),
                  max_compression_mm=float(squeeze.max()), printed_mm2=float(area[-1]),
                  carved_mm2=float(mask.sum())*(40/n)**2,
                  min_area_increment=float(np.diff(area).min()), release_N=float(load[-1]))
    # Free carriage traverses only beyond the last possible contact.
    park = np.array([64*ramp(i,97,134) for i in range(FRAMES)],dtype='f')
    assert not np.any(load[park>0])
    return dict(drive=control,park=park,backing=u,compression=compression,
                ink=ink,relief=mask.astype('uint8'),
                face=face.astype('f'), paper=paper.astype('f')),sub,checks,[
        trace("Press load","N",load), trace("Peak compression","mm",squeeze),
        trace("Ink equivalent","mm²",area)], (
        "Shear-coupled normal Kelvin-Voigt foundation, lumped mass and unilateral contact. "
        "Rigid textured paper. Small-angle fixed registration, no lateral fluid flow. "
        "Pressure-dependent local saturation with effective material constants.")


if __name__ == "__main__":
    scene, directory = sys.argv[1:]
    out = Path(directory)
    wp.config.kernel_cache_dir = str(out/'warp_cache')
    wp.init()
    wp.set_device("cuda:0")
    wp.load_module(device="cuda:0")
    states, steps, checks, traces, limitations = dict(stapler=stapler,paperclip=paperclip,stamp=stamp)[scene]()
    for name,values in states.items():
        if not np.isfinite(values).all():
            raise ValueError(name)
    checks["finite"] = True
    report = dict(scene=scene,frames=FRAMES,fps=24,seed=SEED,substeps=steps,device=DEVICE,
                  warp=wp.__version__,warp_version=wp.__version__,checks=checks,traces=traces,
                  solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=limitations)
    np.savez_compressed(out/'state.npz',**states)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(checks),flush=True)

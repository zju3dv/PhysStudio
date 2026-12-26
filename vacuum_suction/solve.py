"""Reduced-order silicone suction contact. SI units, GPU-only integration."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parent
SCENES = ("glass", "repair", "hook")
FPS, FRAMES, SUB = 24, 144, 400
N = 32
DT = wp.constant(1.0/(FPS*SUB))
wp.set_module_options({"enable_backward": False})

# Force signs: positive F pushes the two surfaces apart. The normal points
# from substrate to cup. The hook uses outward distance and upward height.
@wp.func
def ease(t: float, a: float, b: float):
    u = wp.clamp((t-a)/(b-a), 0., 1.)
    return u*u*u*(10.+u*(6.*u-15.))

@wp.func
def driver(scene: int, t: float):
    x = float(0.)
    h = float(0.)
    angle = float(0.)
    if scene == 0:
        x = .51*ease(t, 1.78, 4.12)
        h = .129-.097*ease(t, .06, 1.13)+.163*(ease(t, 1.35, 2.52)-ease(t, 3.50, 4.65))+.103*ease(t, 4.96, 5.98)
    if scene == 1:
        x = .123
        h = .050-.034*ease(t, .04, 1.06)+.038*ease(t, 1.35, 4.08)+.016*ease(t, 4.67, 5.94)
        angle = .21*ease(t, 1.40, 3.95)-.40*ease(t, 3.86, 4.99)
    if scene == 2:
        # Withdraw the installation support from beneath the bottle.
        x = .285*ease(t, 1.17, 2.33)
        h = -.209-.034*ease(t, .23, 1.68)
    return wp.vec3(x,h,angle)

@wp.kernel
def integrate(scene: int, frame: int, steps: int, state: wp.array2d(dtype=float),
              rim: wp.array2d(dtype=float), result: wp.array3d(dtype=float)):
    lane = wp.tid()
    # Each lane is an independent virtual specimen, lane one fully vented.
    k = float(9200.)
    damp = float(92.)
    a = float(.00322)
    r = float(.038)
    free = float(.039)
    dead = float(.028)
    mass = float(2.415)
    base_leak = float(.035)
    if scene == 1:
        k = 4200.
        damp = 13.
        a = .00105
        r = .020
        free = .020
        dead = .014
        mass = .047
        base_leak = .025
    if scene == 2:
        k = 14000.
        damp = 88.
        a = .00380
        r = .038
        free = .024
        dead = .020
        mass = .76
        base_leak = .68
    if lane >= 2:
        base_leak *= .75+.50*float(lane-2)/29.
    u = state[lane,0]
    z = state[lane,1]
    angle = state[lane,2]
    vu = state[lane,3]
    vz = state[lane,4]
    omega = state[lane,5]
    dp = state[lane,6]
    old_depth = state[lane,7]
    shear = state[lane,8]
    history = state[lane,9]
    slip = state[lane,10]
    for sub in range(steps):
        t = float(frame*400+sub)*DT
        pos = driver(scene,t)
        future = driver(scene,t+DT)
        ca = wp.cos(angle)
        sa = wp.sin(angle)
        # First harmonic of gap on the annulus, and its time derivative.
        g = pos[1]-free-z
        gd = (future[1]-pos[1])/DT-vz
        slope = float(0.)
        sd = float(0.)
        vt = (future[0]-pos[0])/DT-vu
        if scene == 1:
            g = (pos[1]-free)*ca-pos[0]*sa
            gd = ca*(future[1]-pos[1])/DT-omega*(pos[0]*ca+(pos[1]-free)*sa)
            slope = wp.sin(pos[2]-angle)
            sd = wp.cos(pos[2]-angle)*((future[2]-pos[2])/DT-omega)
            vt = sa*(future[1]-pos[1])/DT
        if scene == 2:
            g = u-.059*ca+.113*sa
            gd = vu+(.059*sa+.113*ca)*omega
            slope = sa
            sd = ca*omega
            vt = vz+(.059*ca-.113*sa)*omega
        normal = float(0.)
        moment = float(0.)
        open_flow = float(0.)
        closed = float(0.)
        # Kelvin-Voigt lip sectors. A released sector recovers exponentially.
        # The same sector histories are saved for the deformed mesh.
        for j in range(32):
            arm = r*wp.cos(.19634954085*float(j))
            distance = g+arm*slope
            compression = wp.max(-distance,0.)
            prev = rim[lane,j]
            flex = wp.max(compression,prev*wp.exp(-DT*k/damp))
            gap = wp.max(distance+flex,0.)
            force = wp.max(0.,k*compression-damp*(gd+arm*sd))
            if gap > .000002:
                force = 0.
            else:
                closed += .03125
            normal += force*.03125
            moment += arm*force*.03125
            q = wp.min(gap/.00010,5.)
            open_flow += .03125*q*q*q
            if sub == 0:
                result[lane,frame,20+j] = flex
            rim[lane,j] = flex

        # Isothermal gas. dp is atmospheric minus chamber pressure in Pa.
        # V=A*depth, integrate P*V with frozen conductances over this step.
        depth = wp.clamp(dead+g,.003,dead+.009)
        leak = base_leak+wp.min(6000.,open_flow*155.)
        pump = float(0.)
        target = float(0.)
        if scene == 0:
            if t >= .99 and t < 4.71:
                pump = 42.
                target = 19900.
            if t >= 4.71:
                leak += 120.
        if scene == 1 and t >= .95 and t < 3.70:
            pump = 49.
            target = 16100.
        if old_depth > 0.:
            dp += (101325.-dp)*(depth-old_depth)/depth
        old_depth = depth
        rate = pump+leak
        steady = target*pump/rate
        dp = steady+(dp-steady)*wp.exp(-DT*rate)
        if lane == 1:
            dp = 0.
        # A fully open cavity no longer has a projected suction area.
        vacuum = dp*a*closed
        fn = normal-vacuum
        shear += DT*vt
        mu = float(.68)
        kt = k*1.6
        if scene == 2:
            mu = .245
            creep = shear*(1.-wp.exp(-DT*kt/1110.))
            shear -= creep
            slip += wp.abs(creep)
        bound = normal*mu
        trial = kt*shear+damp*.38*vt
        ft = -wp.clamp(trial,-bound,bound)
        if wp.abs(kt*shear)>bound:
            slip += wp.abs(shear)-bound/kt
            shear = wp.clamp(shear,-bound/kt,bound/kt)
        if scene == 2:
            # Viscous component of wet sliding, only over contacting sectors.
            ft -= 63.*closed*vt

        fu = float(0.)
        fz = -mass*9.81
        torque = float(0.)
        inertia = float(1.)
        damage = float(0.)
        support = float(0.)
        if scene == 0:
            fu = -4.*ft
            fz -= 4.*fn
            if z <= 0.:
                support = wp.max(0.,-fz)
                fu -= wp.clamp(700.*vu,-.50*support,.50*support)
        if scene == 1:
            fz = 0.
            inertia = mass*.156*.156/3.
            torque = -fn*(pos[0]*ca+(pos[1]-free)*sa)-moment*wp.cos(pos[2]-angle)
            torque -= mass*9.81*.078*ca+.033*omega+.041*angle
            # Twelve paired adhesive zones; irreversible bilinear traction
            # envelope, linear unloading at damaged secant stiffness.
            history = wp.max(history,sa)
            for b in range(12):
                xb = .010+.0127*float(b)
                peak = history*xb
                intact = wp.clamp((.0048-peak)/.004,0.,1.)
                remain = intact*.0008/wp.max(.0008,peak)
                damage += (1.-remain)/12.
                torque -= 830.*remain*xb*xb*sa*ca
        if scene == 2:
            fu = fn
            fz += ft
            torque = fn*(.113*ca+.059*sa)+moment*ca+ft*(.059*ca-.113*sa)-.002*omega
            inertia = .00445
            # Clamped bottle base and shoulder contact with tile and shelf.
            # Local coordinates are relative to the COM.
            for b in range(8):
                yy = float(-.032)
                zz = float(-.096)
                if b%2 == 1:
                    yy = .032
                if b//2 == 1:
                    zz = .034
                if b//2 == 2:
                    yy = .012
                    zz = .071
                    if b%2 == 1:
                        yy = -.012
                if b//2 == 3:
                    yy = -.029
                    zz = .142
                    if b%2 == 1:
                        zz = .084
                ry = yy*ca+zz*sa
                rz = zz*ca-yy*sa
                yb = u+ry
                zb = z+rz+.363
                vy = vu+rz*omega
                vzz = vz-ry*omega
                if b < 2 and pos[0] < .061 and yb >= 0. and yb <= .121:
                    # Small installation jack. The floor remains below it.
                    zb = z+rz-pos[1]
                    vzz -= (future[1]-pos[1])/DT
                if yb < 0.:
                    wall = wp.max(0.,-140000.*yb-270.*vy)
                    fu += wall
                    torque += wall*rz
                if zb < 0.:
                    reaction = wp.max(0.,-180000.*zb-325.*vzz)
                    drag = -wp.clamp(140.*vy,-.45*reaction,.45*reaction)
                    support += reaction
                    fu += drag
                    fz += reaction
                    torque += drag*rz-reaction*ry
        if sub == 0:
            result[lane,frame,0] = u
            result[lane,frame,1] = z
            result[lane,frame,2] = angle
            result[lane,frame,3] = vu
            result[lane,frame,4] = vz
            result[lane,frame,5] = omega
            result[lane,frame,6] = dp
            result[lane,frame,7] = a*depth
            result[lane,frame,8] = normal
            result[lane,frame,9] = vacuum
            result[lane,frame,10] = ft
            result[lane,frame,11] = closed
            result[lane,frame,12] = leak
            result[lane,frame,13] = slip
            result[lane,frame,14] = damage
            result[lane,frame,15] = support
            result[lane,frame,16] = pos[0]
            result[lane,frame,17] = pos[1]
            result[lane,frame,18] = pos[2]
            result[lane,frame,19] = g
        vu += DT*fu/mass
        vz += DT*fz/mass
        omega += DT*torque/inertia
        u += DT*vu
        z += DT*vz
        angle += DT*omega
        if scene == 0 and z < 0.:
            z = 0.
            vz = wp.max(0.,vz)
        if scene == 1 and angle < 0.:
            angle = 0.
            omega = wp.max(0.,omega)
    state[lane,0] = u
    state[lane,1] = z
    state[lane,2] = angle
    state[lane,3] = vu
    state[lane,4] = vz
    state[lane,5] = omega
    state[lane,6] = dp
    state[lane,7] = old_depth
    state[lane,8] = shear
    state[lane,9] = history
    state[lane,10] = slip

FIELDS = "u z pitch vu vz omega vacuum_Pa volume_m3 lip_N suction_N friction_N contact_fraction leak_per_s slip_m damage support_N drive_x drive_z drive_pitch mean_gap_m".split()

def main(name, out):
    scene = SCENES.index(name)
    wp.config.kernel_cache_dir = str(out/"warp_cache")
    wp.init()
    device = "cuda:0"
    wp.set_device(device)
    assert wp.get_device().is_cuda
    start = np.zeros((32,11),np.float32)
    if scene == 2:
        start[:,0] = .059-.00380*19000/14000
        start[:,1] = -.113
        start[:,6] = 19000.
    state = wp.array(start, dtype=float, device=device)
    rim = wp.zeros((32,N), dtype=float, device=device)
    result = wp.zeros((32,FRAMES,20+N), dtype=float, device=device)
    for frame in range(FRAMES):
        wp.launch(integrate, dim=32, inputs=[scene,frame,SUB,state,rim,result], device=device)
    batch = result.numpy()
    primary, vent = batch[:2]
    np.savez_compressed(out/"states.npz", scene=name, states=primary, vented=vent,
                        fields=FIELDS, fps=FPS, leak_sweep=batch[2:,:,:20])
    def report(s):
        def when(mask):
            idx = np.flatnonzero(mask)
            return int(idx[0]) if len(idx) else None
        return dict(peak_vacuum_Pa=float(s[:,6].max()), min_volume_m3=float(s[:,7].min()),
                    peak_lip_deflection_m=float(s[:,20:].max()), max_height_m=float(s[:,1].max()),
                    end_u_m=float(s[-1,0]), end_z_m=float(s[-1,1]), peak_pitch_rad=float(s[:,2].max()),
                    peak_damage=float(s[:,14].max()), total_slip_m=float(s[-1,13]),
                    first_closed_frame=when(s[:,11]>.99), first_vacuum_frame=when(s[:,6]>5000),
                    first_drop_frame=when(s[:,1]<-.20), first_large_gap_after_3s=when((np.arange(144)>72)&(s[:,11]<.85)))
    checks = dict(finite=bool(np.isfinite(batch).all()), positive_volume=bool((batch[:,:,7]>0).all()),
                  positive_absolute_pressure=bool((batch[:,:,6]<101325).all()),
                  vented_pressure_zero=bool((vent[:,6]==0).all()))
    if scene == 0:
        checks.update(lift=bool(primary[:,1].max()>.12), transported=bool(abs(primary[-1,0]-.51)<.01),
                      released=bool(primary[-1,1]<.001 and primary[-1,11]==0), vented_no_lift=bool(vent[:,1].max()<.001))
    if scene == 1:
        checks.update(opened=bool(primary[:,2].max()>.15), peel=bool(primary[:,14].max()>.5),
                      leaked=bool(primary[-1,11]==0 and abs(primary[-1,6])<10), vented_closed=bool(vent[:,2].max()<.005))
    if scene == 2:
        checks.update(initial_hold=bool(primary[24,1]>-.13), dropped=bool(primary[-1,1]<-.20),
                      vented_falls_first=bool(vent[60,1]<-.20), lost_seal=bool(primary[-1,9]<1))
    info = dict(scene=name, frames=FRAMES, fps=FPS, substeps=SUB, units="SI", seed=None,
                device=device, gpu=str(wp.get_device().name), warp=wp.__version__, numpy=np.__version__,
                solve_sha256=hashlib.sha256((ROOT/"solve.py").read_bytes()).hexdigest(),
                nominal=report(primary), vented=report(vent), checks=checks,
                leak_sweep=[report(s) for s in batch[2:]], leak_multipliers=np.linspace(.75,1.25,30).tolist(),
                limitations=["Reduced planar rigid dynamics", "Lumped isothermal gas and effective conductances",
                             "Independent viscoelastic lip sectors", "Illustrative parameters, no fitted material data",
                             ["Symmetric equal load sharing","Hinged display on cohesive foundation","Bottle rigidly clipped to preloaded hook"][scene]])
    (out/"metrics.json").write_text(json.dumps(info, indent=2,allow_nan=False))
    print(info["nominal"],info["vented"],checks,flush=True)
    assert all(checks.values()), checks

if __name__ == "__main__":
    main(sys.argv[1],Path(sys.argv[2]).resolve())

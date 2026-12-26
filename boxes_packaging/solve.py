"""Reduced folded board dynamics and a cohesive peel strip. Millimetres, radians, seconds."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import warp as wp

FRAMES = 144
SUB = 64
DEVICE = "cuda:0"


@wp.func
def ramp(t: float, a: float, b: float):
    s = wp.clamp((t-a)/(b-a), 0.0, 1.0)
    return s*s*(3.0-2.0*s)


@wp.func
def crease(state: wp.vec3, shoe: float, limit: float, load: float,
           memory: float, dt: float):
    # Reduced torque per inertia. Unilateral shoe and opposing board contact.
    q = state[0]
    w = state[1]
    p = state[2]
    force = 8000.0*wp.max(0.0, shoe-q)
    stop = 24000.0*wp.max(0.0, q-limit)
    acc = force-stop+load-430.0*(q-p)-23.0*w
    # Implicit dry hinge friction (including Coulomb sliding on the die).
    trial = w+dt*acc
    w = wp.sign(trial)*wp.max(0.0, wp.abs(trial)-dt*(5.0+0.035*(force+stop)))
    q += dt*w
    if q < 0.0:
        q = 0.0
        w = 0.0
    # Perfect plastic return map about a migrating rest angle.
    p += memory*((q-p)-wp.clamp(q-p, -0.029, 0.029))
    return wp.vec3(q, w, p)


@wp.kernel
def form(history: wp.array2d(dtype=float), steps: int, dt: float):
    run = wp.tid()
    memory = float(1.0)
    if run == 1:
        memory = 0.0
    x = wp.vec3(0.0)
    y = wp.vec3(0.0)
    dust = wp.vec3(0.0)
    cover = wp.vec3(0.0)
    right = 1.57079633
    for j in range(steps*143+1):
        t = float(j)*dt
        # Split folding dies. Minor upper tools withdraw before the second tuck.
        a = right*ramp(t, 0.14, 1.52)
        b = right*ramp(t, 0.93, 2.48)
        c = right*(ramp(t, 2.52, 3.54)-ramp(t, 3.72, 4.32))
        d = right*(ramp(t, 4.28, 5.39)-ramp(t, 5.53, 6.06))
        x = crease(x, a, right, -12.0*wp.cos(x[0]), memory, dt)
        y = crease(y, b, right, -12.0*wp.cos(y[0]), memory, dt)
        # Absolute angular gravity torque and compression stop at corner folds.
        dust = crease(dust, c, right, -19.0*wp.cos(x[0]+dust[0]), memory, dt)
        # At the overlapping outer edge of the minor flap the cover's lower
        # face may descend by the available height minus the 3 mm caliper.
        gap = 88.0*wp.sin(y[0])-85.0*wp.sin(x[0])-61.0*wp.sin(x[0]+dust[0])-3.0
        cap = 1.605
        if dust[0] > 1.3 and y[0] > 1.5:
            cap = wp.min(cap, right+gap/83.0)
        cover = crease(cover, d, cap, -16.0*wp.cos(y[0]+cover[0]), memory, dt)
        if j%steps == 0:
            f = run*144+j//steps
            history[f,0] = x[0]
            history[f,1] = y[0]
            history[f,2] = dust[0]
            history[f,3] = cover[0]
            history[f,4] = a
            history[f,5] = b
            history[f,6] = c
            history[f,7] = d
            history[f,8] = dust[2]
            history[f,9] = cover[2]
            history[f,10] = 83.0*(cap-cover[0])


@wp.kernel
def close_lid(history: wp.array2d(dtype=float), steps: int, dt: float):
    run = wp.tid()
    q = float(1.22)
    w = float(0.0)
    flex = float(0.18)
    speed = float(0.0)
    locked = int(0)
    for j in range(steps*143+1):
        t = float(j)*dt
        arm = 1.22-1.062*ramp(t, 0.26, 3.52)-0.216*ramp(t, 3.42, 4.92)
        lift = ramp(t, 5.06, 5.88)
        # Preloaded rear hinge opposed by gravity and a sprung vacuum head.
        moment = 55.0*(1.29-q)-46.4*wp.cos(q)-8.0*w
        if t < 5.06:
            moment += 635.0*(arm-q)-30.0*w
        moment += 6200.0*wp.max(0.0, -q)
        # Tip in outward/downward coordinates. A flared keeper cam converts
        # insertion force to bending of the pre-creased tongue.
        u = 317.0*wp.cos(q)-155.0+38.0*wp.sin(q+flex)
        depth = 38.0*wp.cos(q+flex)-317.0*wp.sin(q)-13.0
        engage = ramp(depth, -3.0, 0.5)
        edge = 164.0+wp.clamp(8.0-depth, 0.0, 8.0)
        contact = 3300.0*engage*wp.max(0.0, u-edge)/38.0
        bend = 240.0*(0.18-flex)-14.0*speed-contact
        if contact > 0.0:
            bend -= 38.0*speed
        moment += 0.008*contact*(0.21-0.14*wp.tanh(30.0*w))
        if run == 0 and depth > 22.0 and u < 165.3 and u > 159.0:
            locked = 1
        if locked == 1:
            moment -= 9400.0*wp.max(0.0, q-0.004)
            if q > 0.004:
                moment -= 82.0*w
        w += moment*dt
        q += w*dt
        speed += bend*dt
        flex += speed*dt
        if j%steps == 0:
            f = run*144+j//steps
            history[f,0] = q
            history[f,1] = flex
            history[f,2] = arm
            history[f,3] = lift
            history[f,4] = depth
            history[f,5] = u
            history[f,6] = float(locked)
            history[f,7] = contact


@wp.func
def clamp_position(t: float):
    s = 252.0*ramp(t, 0.14, 3.83)
    travel = ramp(t, 3.64, 5.38)
    return wp.vec2(-126.0+s-0.6*(36.0+s)+456.0*travel, 0.8*(36.0+s)+455.0*travel)


@wp.kernel
def peel(pos: wp.array(dtype=wp.vec2), last: wp.array(dtype=wp.vec2),
         bond: wp.array(dtype=int), archive: wp.array2d(dtype=wp.vec2),
         sites: wp.array2d(dtype=int), history: wp.array2d(dtype=float),
         steps: int, dt: float):
    # Each CUDA lane owns one whole serial Gauss-Seidel chain, including
    # its flap coupling. No simultaneous writes between counterfactuals.
    run = wp.tid()
    start = run*65
    for i in range(65):
        x = wp.vec2(-126.0+4.5*float(i-8), 0.0)
        glue = int(1)
        if i < 8:
            x = wp.vec2(-126.0-2.7*float(8-i), 3.6*float(8-i))
            glue = 0
        if run == 1:
            glue = 0
        pos[start+i] = x
        last[start+i] = x
        bond[start+i] = glue
    q = float(0.0)
    w = float(0.0)
    r = float(0.0)
    v = float(0.0)
    for j in range(steps*143+1):
        t = float(j)*dt
        before = q
        # A paired mode of two long flaps, and another for the shorter ears.
        w += dt*(39.0*(2.43-q)-9.5*w-12.0*wp.cos(q))
        q += dt*w
        v += dt*(49.0*(2.34-r)-10.4*v-16.0*wp.cos(r))
        r += dt*v
        pos[start] = clamp_position(t)
        for i in range(start+1,start+65):
            p = pos[i]
            pos[i] = p+(p-last[i])*(1.0-4.0*dt)-wp.vec2(0.0, 9810.0*dt*dt)
            last[i] = p
        for sweep in range(steps//4):
            ties = int(0)
            for k in range(1,65):
                i = start+k
                if sweep%2 == 1:
                    i = start+65-k
                d = pos[i]-pos[i-1]
                corr = wp.normalize(d)*(wp.length(d)-4.5)
                if i == start+1:
                    pos[i] = pos[i]-corr
                else:
                    pos[i] = pos[i]-0.5*corr
                    pos[i-1] = pos[i-1]+0.5*corr
            # Bending regularizer and finite opening cohesive links.
            for k in range(1,65):
                i = start+k
                if k < 64:
                    curl = (pos[i+1]+pos[i-1]-2.0*pos[i])*0.011
                    pos[i] = pos[i]+2.0*curl
                    if k > 1:
                        pos[i-1] = pos[i-1]-curl
                    pos[i+1] = pos[i+1]-curl
                p = pos[i]
                z = 88.0*wp.sin(q)
                if bond[i] == 1:
                    delta = p-wp.vec2(4.5*float(k-8)-126.0,z)
                    if wp.length(delta) > 0.68:
                        bond[i] = 0
                    else:
                        ties += 1
                        p -= 0.52*delta
                        q += 0.0028*0.52*delta[1]/88.0
                # A released strip still rests on the seam until it clears.
                if wp.abs(p[0]) < 134.0 and q < 0.71 and p[1] < z:
                    q += 0.0028*(p[1]-z)/88.0
                    p = wp.vec2(p[0],z)
                pos[i] = p
            # The two adhesive lands on opposite sides of the seam resist
            # transverse opening even if the centerline moves with the board.
            # Parallel angular bond compliance, removed site by site.
            q = wp.clamp(q/(1.0+0.00085*float(ties)),0.0,3.05)
        w = (q-before)/dt
        # Contact with the underside of an overlapping outer flap.
        if q < 1.43:
            height = 1.1+9.0*wp.tan(q)
            if 51.0*wp.sin(r) > height:
                r = wp.asin(wp.min(1.0,height/51.0))
                v = wp.min(0.0,v)
        if j%steps == 0:
            f = run*144+j//steps
            history[f,0] = q
            history[f,1] = r
            for i in range(65):
                archive[f,i] = pos[start+i]
                sites[f,i] = bond[start+i]


def solve(scene, out):
    wp.config.kernel_cache_dir = str(out / 'warp_cache')
    wp.config.enable_backward = False
    wp.init()
    wp.set_device("cuda:0")
    hist = wp.zeros((2*FRAMES, 11), dtype=float, device=DEVICE)
    args = [hist, SUB, 1./(24*SUB)]
    state = {}
    if scene == 'unbox':
        strip = wp.zeros((288, 65), dtype=wp.vec2, device=DEVICE)
        attached = wp.zeros((288, 65), dtype=int, device=DEVICE)
        args = [wp.zeros(130, dtype=kind, device=DEVICE)
                for kind in (wp.vec2, wp.vec2, int)] + [strip, attached] + args
    kernel = dict(carton=form, pizza=close_lid, unbox=peel)[scene]
    wp.launch(kernel, dim=2, inputs=args, device="cuda:0")
    data = hist.numpy().reshape(2, FRAMES, -1)
    assert np.isfinite(data).all()
    q, ctrl = data
    state.update(q=q, control=ctrl)
    traces = []
    checks = dict(finite=True)

    def trace(label, unit, series):
        assert len(series) == FRAMES and np.isfinite(series).all()
        traces.append(dict(label=label, unit=unit, values=series.tolist()))

    if scene == 'carton':
        trace('End walls', 'deg', np.degrees(q[:, 0]))
        trace('Dust fold', 'deg', np.degrees(q[:, 2]))
        trace('Top fold', 'deg', np.degrees(q[:, 3]))
        checks.update(final_degrees=np.degrees(q[-1, :4]).tolist(),
                      retained_set_deg=float(np.degrees(q[-1, 8])),
                      elastic_dust_deg=float(np.degrees(ctrl[-1, 2])),
                      max_compression_mm=float(max(0., -q[:, 10].min())))
        limits = ('Symmetric rigid facets with mass-normalized crease moments and lumped '
                  'die friction. Local corner stops and tip-plane overlap contact only. '
                  'No global collision search, flute crushing or panel buckling.')
    elif scene == 'pizza':
        trace('Lid angle', 'deg', np.degrees(q[:, 0]))
        trace('Tongue bend', 'deg', np.degrees(0.18-q[:, 1]))
        trace('Insertion', 'mm', np.maximum(q[:, 4], 0.))
        locks = np.flatnonzero(q[:, 6])
        checks.update(capture_frame=int(locks[0]) if locks.size else -1,
                      latched_deg=float(np.degrees(q[-1, 0])),
                      free_deg=float(np.degrees(ctrl[-1, 0])),
                      peak_flex_deg=float(np.degrees(0.18-q[:, 1].min())),
                      max_insertion_mm=float(q[:, 4].max()))
        limits = ('Single tongue bending mode and lumped tapered guide with engagement '
                  'threshold and unilateral shoulder stop. Rigid tray, static food, '
                  'no local tearing or vacuum seal model.')
    else:
        tape = strip.numpy().reshape(2, FRAMES, 65, 2)
        bonds = attached.numpy().reshape(2, FRAMES, 65)
        assert np.isfinite(tape).all()
        state.update(tape=tape[0], bonds=bonds[0])
        remaining = bonds[0].sum(1)
        released = np.flatnonzero(remaining == 0)
        strain = np.linalg.norm(np.diff(tape[0], axis=1), axis=2)/4.5-1.
        trace('Released length', 'mm', np.minimum(252., (57-remaining)*4.5))
        trace('Outer flaps', 'deg', np.degrees(q[:, 0]))
        trace('Inner flaps', 'deg', np.degrees(q[:, 1]))
        checks.update(release_frame=int(released[0]) if released.size else -1,
                      irreversible=bool((np.diff(remaining) <= 0).all()),
                      bonded_at_start=int(remaining[0]), bonded_at_end=int(remaining[-1]),
                      final_degrees=np.degrees(q[-1, :2]).tolist(),
                      taped_deg_at_1s=float(np.degrees(q[24, 0])),
                      untaped_deg_at_1s=float(np.degrees(ctrl[24, 0])),
                      max_abs_strain=float(abs(strain).max()))
        limits = ('Uniform-width tape reduced to its longitudinal section with sixteen '
                  'projection sweeps, effective cohesive threshold and fixed transverse '
                  'profile. Flap pairs move symmetrically. No twist, tape self-contact '
                  'or calibrated peel strength.')
    np.savez(out/'state.npz', **state)
    info = dict(scene=scene, frames=FRAMES, fps=24, seed=731, substeps=SUB,
                device=DEVICE, warp=wp.__version__, warp_version=wp.__version__,
                solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                checks=checks, traces=traces, limitations=limits)
    (out/'metrics.json').write_text(json.dumps(info, indent=2, allow_nan=False))
    print(scene, checks, flush=True)


if __name__ == '__main__':
    solve(sys.argv[1], Path(sys.argv[2]))

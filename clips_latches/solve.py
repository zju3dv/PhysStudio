"""GPU reduced-order contact models. Millimetres, newtons, seconds."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import warp as wp

NAMES = ("cableclip", "buckle", "battery")
FPS, FRAMES, SUB = 24, 144, 2048
DT = wp.constant(1.0 / (24 * 2048))
wp.set_module_options({"enable_backward": False})


@wp.func
def stroke(t: float, a: float, b: float):
    s = wp.clamp((t-a)/(b-a), 0.0, 1.0)
    return s*s*(3.0-2.0*s)


@wp.func
def boundary(kind: int, t: float, test: int):
    # Displacement of remote spring anchor and inward punch travel.
    d = float(0.0)
    p = float(-6.0)
    if kind == 0:
        d = 15.8-10.22*stroke(t, 0.22, 2.64)
        if test != 2:
            d += 2.65*(stroke(t, 2.95, 3.94)-stroke(t, 4.52, 5.54))
    elif kind == 1:
        d = -26.0+26.42*stroke(t, 0.14, 2.40)-3.52*stroke(t, 2.67, 3.40)
        d -= 21.9*stroke(t, 4.40, 5.82)
        if test != 2:
            p += 9.78*(stroke(t, 3.24, 4.38)-stroke(t, 4.52, 5.24))
    else:
        d = -19.0+19.34*stroke(t, 0.18, 2.61)-2.34*stroke(t, 2.84, 3.39)
        d -= 16.5*stroke(t, 4.38, 5.82)
        if test != 2:
            p += 8.47*(stroke(t, 3.25, 4.31)-stroke(t, 4.63, 5.45))
    if test == 4:
        p = -6.0
        d = -26.0
        if kind == 0:
            d = 15.8
        elif kind == 2:
            d = -19.0
    return wp.vec2(d, p)


@wp.func
def clearance(kind: int, u: float, q: float):
    # Signed separating gaps and their Jacobian wrt travel and tip bending.
    # Positive u is cable height, plug insertion or negative lid arc length.
    if kind == 0:
        r = wp.sqrt((u-9.8)*(u-9.8)+(2.37+q)*(2.37+q))
        return wp.vec3(r-4.30, (u-9.8)/r, (2.37+q)/r)
    if kind == 1:
        # Lip x=[-8,0], y=9. Cam starts at (5,12.2), slope -0.55.
        gap = wp.vec3(q-3.2, 0.0, 1.0)
        ramp = (q-3.2-0.55*(u+13.0))*0.8762159
        if ramp > gap[0]:
            gap = wp.vec3(ramp, -0.55*0.8762159, 0.8762159)
        if u+0.8 > gap[0]:
            gap = wp.vec3(u+0.8, 1.0, 0.0)
        return gap
    # Both corners of the retaining rim in the rotating hatch frame.
    a = -u/53.0
    c = wp.cos(a)
    s = wp.sin(a)
    gap = wp.vec3(q-1.8+53.0*(c-1.0)-1.45*s, s+1.45*c/53.0, 1.0)
    ramp = (q-1.8+53.0*(c-1.0)+0.60*(53.0*s-3.0))*0.85749293
    if ramp > gap[0]:
        gap = wp.vec3(ramp, (s-0.60*c)*0.85749293, 0.85749293)
    stop = 2.0-53.0*s-1.45*c
    if stop > gap[0]:
        gap = wp.vec3(stop, c-1.45*s/53.0, 0.0)
    return gap


@wp.func
def reaction(g: wp.vec3, v: float, w: float, mu: float):
    # Compliant unilateral contact, compressive damping, regularized Coulomb.
    fn = float(0.0)
    ft = float(0.0)
    if g[0] < 0.0:
        vn = g[1]*v+g[2]*w
        vt = g[2]*v-g[1]*w
        fn = wp.max(0.0, -110.0*g[0]-0.008*vn)
        ft = -mu*fn*wp.clamp(vt/6.0, -1.0, 1.0)
    return wp.vec3(g[1]*fn+g[2]*ft, g[2]*fn-g[1]*ft, fn)


@wp.kernel
def solve(kind: int, frame: int, steps: int, state: wp.array2d(dtype=float),
          result: wp.array3d(dtype=float)):
    lane = wp.tid()
    u = state[lane, 0]
    v = state[lane, 1]
    q1 = state[lane, 2]
    w1 = state[lane, 3]
    q2 = state[lane, 4]
    w2 = state[lane, 5]
    mass = float(0.000008)
    k = float(0.78)
    drive_k = float(1.10)
    mu = float(0.24)
    if kind == 1:
        mass = 0.000020
        drive_k = 1.80
        k = 0.93
        mu = 0.18
    elif kind == 2:
        mass = 0.000005
        drive_k = 1.55
        k = 1.36
        mu = 0.19
    if lane == 3:
        mu = 0.0
    if lane >= 5:
        k *= 0.85+0.30*float(lane-5)/26.0
    max_pen = float(0.0)
    max_load = float(0.0)
    for j in range(steps):
        t = float(frame*2048+j)*DT
        b = boundary(kind, t, lane)
        delta = b[0]-u
        pull = drive_k*delta
        if kind == 0:
            # Two equal guided cable spans, with extensional hardening.
            pull += 0.035*delta*delta*delta
        f = pull-0.021*v
        if kind == 0:
            f += wp.max(0.0, 160.0*(5.55-u))
        else:
            f -= wp.max(0.0, 180.0*u)
        if kind == 2:
            f += 0.043*wp.cos(u/53.0)
        total = float(0.0)
        squeeze = float(0.0)
        old1 = q1
        old2 = q2
        for side in range(2):
            q = q1
            w = w1
            if side == 1:
                q = q2
                w = w2
            if kind != 2 or side == 0:
                g = clearance(kind, u, q)
                rf = reaction(g, v, w, mu)
                if lane != 1:
                    f += rf[0]
                    total += rf[2]
                    max_pen = wp.max(max_pen, -g[0])
                else:
                    rf = wp.vec3(0.0, 0.0, 0.0)
                fq = rf[1]-k*q-0.011*w
                # Fixed jaws in the socket window. Once the tab traverses
                # the punch, contact transfers to its sloping nose.
                if kind != 0:
                    tool = wp.vec3(q-b[1], 0.0, 1.0)
                    if kind == 1:
                        plane = (q-b[1]-0.55*(u+3.0))*0.8762159
                        if plane > tool[0]:
                            tool = wp.vec3(plane, -0.55*0.8762159, 0.8762159)
                    grip = reaction(tool, v, w, 0.10)
                    f += grip[0]
                    fq += grip[1]
                    squeeze += grip[2]
                # Effective mass referred to the flexure tip.
                w += DT*fq/0.0000012
                q += DT*w
                if side == 0:
                    q1 = q
                    w1 = w
                else:
                    q2 = q
                    w2 = w
        max_load = wp.max(max_load, total)
        if j == 0:
            result[lane, frame, 0] = u
            result[lane, frame, 1] = old1
            result[lane, frame, 2] = old2
            result[lane, frame, 3] = b[0]
            result[lane, frame, 4] = b[1]
            result[lane, frame, 5] = pull
            result[lane, frame, 6] = total
            result[lane, frame, 7] = squeeze
            result[lane, frame, 8] = v
        v += DT*f/mass
        u += DT*v
    result[lane, frame, 9] = max_pen
    result[lane, frame, 10] = max_load
    state[lane, 0] = u
    state[lane, 1] = v
    state[lane, 2] = q1
    state[lane, 3] = w1
    state[lane, 4] = q2
    state[lane, 5] = w2


FIELDS = "travel bend_a bend_b drive punch traction normal squeeze speed max_penetration peak_normal".split()


def main(scene, out):
    kind = NAMES.index(scene)
    wp.config.kernel_cache_dir = str(out/'warp_cache')
    wp.init()
    wp.set_device("cuda:0")
    assert wp.get_device().is_cuda
    initial = np.zeros((32, 6), dtype=np.float32)
    initial[:, 0] = (15.8, -26., -19.)[kind]
    state = wp.array(initial, dtype=float, device="cuda:0")
    result = wp.zeros((32, FRAMES, len(FIELDS)), dtype=float, device="cuda:0")
    for frame in range(FRAMES):
        wp.launch(solve, dim=32, inputs=[kind, frame, SUB, state, result], device="cuda:0")
    batch = result.numpy()
    if not np.isfinite(batch).all() or not np.isfinite(state.numpy()).all():
        raise ArithmeticError("Nonfinite CUDA trajectory")
    s, free, held, smooth, idle = batch[:5]
    np.savez_compressed(out/'state.npz', scene=scene, fps=FPS, fields=FIELDS, states=s,
                        lip_removed=free, control=held, frictionless=smooth, unloaded=idle,
                        stiffness_sweep=batch[5:])
    u, q, _, d, p, load, normal, squeeze, velocity, pen, peak = s.T
    checks = dict(finite=True, bounded_penetration=bool(pen.max() < .24),
                  unloaded=bool(abs(idle[:, 1]).max() < .001),
                  friction_changes_motion=bool(abs(smooth[:, 0]-u).max() > .005),
                  bent_on_entry=bool(q[:62].max() > (1.5, 2.8, 1.5)[kind]),
                  snapped=bool(abs(q[66]) < .12),
                  under_load=bool(abs(load[87:100]).max() > .65))
    if kind == 0:
        checks.update(seated=bool(u[66] < 6.), trapped=bool(u[96:108].max() < 7.6),
                      unrestrained_lifts=bool(free[105, 0] > 8.0),
                      relaxed=bool(u[-1] < 6.0 and abs(load[-1]) < .1))
    else:
        checks.update(seated=bool(u[62] > -.25), retained=bool(u[88] > -1.),
                      no_lip_slips=bool(free[88, 0] < -1.75),
                      squeeze_contact=bool(squeeze.max() > 1.0),
                      no_squeeze_retained=bool(held[-1, 0] > -1.3),
                      released=bool(u[-1] < -16. and abs(q[-1]) < .10))
    def describe(a):
        return dict(entry_max_bend_mm=float(a[:62, 1].max()),
                    entry_peak_normal_N=float(a[:62, 10].max()),
                    peak_penetration_mm=float(a[:, 9].max()),
                    test_travel_mm=float(a[88 if kind else 105, 0]),
                    end_travel_mm=float(a[-1, 0]))
    traces = [
        dict(label=("Cable height", "Plug travel", "Opening angle")[kind],
             unit="deg" if kind == 2 else "mm",
             values=(np.rad2deg(-u/53.) if kind == 2 else u).tolist()),
        dict(label=("Jaw spread", "Tab flex", "Catch flex")[kind], unit="mm",
             values=(q+s[:, 2] if not kind else q).tolist()),
        dict(label="Drive force", unit="N", values=load.tolist())]
    metrics = dict(scene=scene, frames=FRAMES, fps=FPS, substeps=SUB, seed=0,
                   device="cuda:0", gpu=str(wp.get_device().name),
                   warp=wp.__version__, warp_version=wp.__version__,
                   solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   checks=checks, traces=traces, nominal=describe(s), lip_removed=describe(free),
                   no_pull_or_release=describe(held), frictionless=describe(smooth),
                   stiffness_sweep=[describe(x) for x in batch[5:]],
                   limitations="Guided rigid motion with lumped cantilever modes, compliant "
                   "piecewise contact and velocity-regularized friction. Effective parameters "
                   "are illustrative. No plasticity, webbing motion relative to its anchors, "
                   "cable torsion or distributed shell deformation.")
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics['nominal'], checks, flush=True)
    assert all(checks.values()), checks


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve())

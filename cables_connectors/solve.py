"""Guided connector carriage, compliant leads and unilateral locks. Units mm, s."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

SCENES = ('usbc', 'ethernet', 'ribbon')
N = 25
SUB = (32, 32, 48)
ITERS = 14
DEVICE = 'cuda:0'
wp.config.enable_backward = False


def commands(mode, frame):
    """Motor encoder targets, remote lead guide and lock tool stroke."""
    def move(a, b):
        t = min(1., max(0., (frame-a)/(b-a)))
        return t*t*(3.-2.*t)

    if mode == 0:
        x = -9.+7.3*move(5, 47)+8.7*move(43, 84)-2.2*move(91, 109)+1.8*move(114, 136)
        y = 3.8-3.64*move(2, 48)
        z = 1.65-1.53*move(10, 49)
        tail = (-82.+17.*move(27, 89)+3.*move(90, 135),
                -11.+30.*move(4, 73)-33.*move(82, 139), 2.)
        tool = 0.
    elif mode == 1:
        x = -9.+11.*move(4, 42)+12.*move(37, 65)-4.6*move(70, 83)-19.*move(96, 139)
        y = 2.4-2.34*move(3, 34)-2.*move(124, 142)
        z = 1.6-1.56*move(4, 34)+1.*move(127, 142)
        tail = (-92.+23.*move(10, 72)-23.*move(100, 142),
                10.-25.*move(5, 68)+24.*move(89, 140), -2.)
        tool = 9.1-5.32*move(82, 98)+5.32*move(126, 141)
    else:
        x = -7.+5.45*move(4, 44)+5.55*move(41, 80)-1.64*move(122, 140)
        y = -1.25+1.29*move(2, 40)
        z = 1.1-1.07*move(8, 46)
        tail = (-53.+15.*move(15, 81)-3.*move(96, 140), y, .2)
        tool = 1.49-1.5*move(83, 119)+1.5*move(123, 143)
    return np.array([[x, y, z], tail, [tool, 0., 0.]], dtype=np.float32)


# Two identical lanes. Only the second has the indicated control intervention.
@wp.kernel
def predict(x: wp.array(dtype=wp.vec3), old: wp.array(dtype=wp.vec3),
            v: wp.array(dtype=wp.vec3), lock: wp.array(dtype=wp.vec3),
            ctl: wp.array(dtype=wp.vec3), h: float, offset: float, mode: int):
    i = wp.tid()
    j = i % 25
    lane = wp.min(1, wp.max(i-24, 0))
    p = x[i]
    old[i] = p
    if j == 1:
        # Two longitudinal guide bearings suppress rotation. The clamp
        # carriage floats against a Kelvin-Voigt mount on the motor slide.
        goal = ctl[0]-wp.vec3(offset, 0., 0.)
        p = p + h*(1.-185.*h)*v[i] + (h*h*12500.)*(goal-p)
        state = lock[lane]
        a = state[0]
        speed = state[1]
        if mode == 1:
            a = a + h*(1.-130.*h)*speed - h*h*34000.*a
            # Press shoe contacts the tail 17 mm from its flexure root.
            low = (7.12-ctl[2][0])/1.93
            a = wp.clamp(wp.max(a, low), 0., 1.78)
        if mode == 2:
            # Bistable hinge and one-sided closing fork.
            a = a + h*(1.-60.*h)*speed + h*h*680.*wp.sin(2.45*(a-0.67))
            if lane == 0:
                a = wp.min(a, ctl[2][0])
            a = wp.clamp(a, 0., 1.32)
        lock[lane] = wp.vec3(a, state[0], 0.)
    if j > 1 and j < 24:
        p = p + h*(1.-29.*h)*v[i] + wp.vec3(0., 0., -9810.*h*h)
    if j == 24:
        p = ctl[1]
    x[i] = p


@wp.func
def mobility(j: int):
    w = float(1.)
    if j == 0 or j == 24:
        w = 0.
    if j == 1:
        w = 0.004
    return w


@wp.kernel
def bend(x: wp.array(dtype=wp.vec3), color: int, mode: int):
    t = wp.tid()
    j = (t % 8)*3+color
    i = wp.min(1, wp.max(t-7, 0))*25+j
    if j < 23:
        a = mobility(j)
        b = mobility(j+1)
        c = mobility(j+2)
        d = x[i]-2.*x[i+1]+x[i+2]
        # Curvature in the stiff edgewise direction of a no-twist strip.
        k = float(0.41)
        if mode == 1:
            k = 0.54
        if j < 4:
            k = 0.81
        delta = k*d
        if mode == 2:
            delta = wp.vec3(0.19*d[0], 0.94*d[1], 0.19*d[2])
        corr = delta/(a+4.*b+c)
        x[i] = x[i]-a*corr
        x[i+1] = x[i+1]+(2.*b)*corr
        x[i+2] = x[i+2]-c*corr


@wp.kernel
def stretch(x: wp.array(dtype=wp.vec3), color: int, ds: float, mode: int):
    t = wp.tid()
    j = (t % 12)*2+color
    i = wp.min(1, wp.max(t-11, 0))*25+j
    if j > 0:
        a = mobility(j)
        b = mobility(j+1)
        d = x[i+1]-x[i]
        corr = ((wp.length(d)-ds)/(a+b))*wp.normalize(d)
        if mode == 2:
            # With roll and yaw guided, a lateral step shears the strip
            # across its width. Resist it without biasing sagittal bending.
            corr = corr+wp.vec3(0., 0.55*d[1]/(a+b), 0.)
        x[i] = x[i]+a*corr
        x[i+1] = x[i+1]-b*corr


@wp.kernel
def contact(x: wp.array(dtype=wp.vec3), old: wp.array(dtype=wp.vec3),
            lock: wp.array(dtype=wp.vec3), mode: int, offset: float,
            ds: float, depth: float, floor_z: float):
    i = wp.tid()
    lane = wp.min(1, wp.max(i-24, 0))
    j = i % 25
    if j == 1:
        p = x[i]
        u = wp.min(depth, p[0]+offset)
        last = old[i][0]+offset
        y = p[1]
        z = p[2]
        a = lock[lane][0]
        captured = float(0.)
        cy = float(0.135)
        cz = float(0.095)
        if mode == 1:
            cy = 0.18
            cz = 0.15
            # Shoulder passes the far edge at x=2.8 (8.8 behind tip).
            # Cam slope trades axial travel against cantilever deflection.
            if last >= 11.6 and a < 1.32 and lane == 0:
                u = wp.max(u, 11.6)
                captured = 1.
            if u < 11.6 and u > 2.:
                need = wp.min(1.36, 0.2*(u-2.))
                violation = wp.max(0., need-a)
                if u < 8.8:
                    u = u-0.018*violation
                a = a+violation
        if mode == 2:
            cy = 0.11
            cz = 0.065
            # Test the previous seated configuration. The candidate may
            # already be outside the stop during a withdrawal substep.
            if a < 0.09 and last >= 3.45:
                captured = 1.
                u = wp.max(u, 3.50)
        if mode == 0 and lane == 0 and last > 6.28:
            # A limited holding impulse at the spring clips. Breakaway
            # above the proof stroke, within the sliding mount's travel.
            if last-u < 0.065:
                u = wp.max(u, 6.32)
                captured = 1.
        # Flared entrance, then hard guide lands. The alignment drive
        # brings the nose into the funnel before positive feed.
        if u > -0.6:
            flare = wp.max(0., -u)*0.65
            y = wp.clamp(y, -cy-flare, cy+flare)
            z = wp.clamp(z, -cz-flare, cz+flare)
        x[i] = wp.vec3(u-offset, y, z)
        x[i-1] = x[i]+wp.vec3(ds, 0., 0.)
        lock[lane] = wp.vec3(a, lock[lane][1], captured)
    if j > 1 and j < 24:
        p = x[i]
        if p[2] < floor_z:
            d = p-old[i]
            slip = wp.vec3(d[0], d[1], 0.)
            p = p-wp.min(wp.length(slip), 0.34*(floor_z-p[2]))*wp.normalize(slip)
            x[i] = wp.vec3(p[0], p[1], floor_z)


@wp.kernel
def finish(x: wp.array(dtype=wp.vec3), old: wp.array(dtype=wp.vec3),
           v: wp.array(dtype=wp.vec3), lock: wp.array(dtype=wp.vec3), h: float):
    i = wp.tid()
    v[i] = (x[i]-old[i])/h
    if i % 25 == 1:
        lane = wp.min(1, wp.max(i-24, 0))
        s = lock[lane]
        lock[lane] = wp.vec3(s[0], (s[0]-s[1])/h, s[2])


def solve(scene, out):
    mode = SCENES.index(scene)
    wp.config.kernel_cache_dir = str(out/'warp_cache')
    wp.init()
    wp.set_device("cuda:0")
    ds = [2.5, 2.5, 1.65][mode]
    base = [20., 30., 10.][mode]
    depth = [6.45, 13.2, 3.6][mode]
    floor = [-2.25, -9., -.52][mode]
    offset = base+ds
    driver = commands(mode, 0)
    p0 = driver[0]-[base, 0., 0.]
    t = np.linspace(0., 1., N)[:, None]
    initial = p0+(driver[1]-p0)*t
    initial[:, 2 if mode == 2 else 1] += (5. if mode == 2 else 10.)*np.sin(t[:, 0]*np.pi)**2
    initial[1] = p0-[ds, 0., 0.]

    def vec(a):
        return wp.array(np.asarray(a, dtype=np.float32), dtype=wp.vec3, device=DEVICE)

    x = vec(np.tile(initial, (2, 1)))
    v = wp.zeros_like(x)
    old = wp.empty_like(x)
    lock = vec([[1.32 if mode == 2 else 0., 0., 0.]]*2)
    ctl = vec(driver)
    steps = SUB[mode]
    h = 1./(24*steps)
    wp.load_module(device=DEVICE)
    with wp.ScopedCapture() as capture:
        wp.launch(predict, dim=N*2, inputs=[x, old, v, lock, ctl, h, offset, mode], device="cuda:0")
        for _ in range(ITERS):
            for c in range(3):
                wp.launch(bend, dim=16, inputs=[x, c, mode], device="cuda:0")
            for c in range(2):
                wp.launch(stretch, dim=24, inputs=[x, c, ds, mode], device="cuda:0")
            wp.launch(contact, dim=N*2, inputs=[x, old, lock, mode, offset, ds, depth, floor], device="cuda:0")
        wp.launch(finish, dim=N*2, inputs=[x, old, v, lock, h], device="cuda:0")

    leads, locks, motors = [], [], []
    for frame in range(-12, 144):
        for sub in range(steps):
            driver = commands(mode, frame-1+(sub+1)/steps)
            ctl.assign(driver)
            wp.capture_launch(capture.graph)
        if frame < 0:
            continue
        leads.append(x.numpy().reshape(2, N, 3).copy())
        locks.append(lock.numpy().copy())
        motors.append(driver)
        if frame % 24 == 0 or frame == 143:
            print(frame, 'tip', leads[-1][:, 0, 0]+base, 'lock', locks[-1][:, 0], flush=True)

    rod, locks, motors = map(np.asarray, (leads, locks, motors))
    for a in (rod, locks, motors):
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite trajectory')
    tip = rod[:, :, 0]+[base, 0., 0.]
    pos = tip[:, 0, 0]
    angle = locks[:, 0, 0]
    ctrl = tip[:, 1, 0]
    strain = np.linalg.norm(np.diff(rod, axis=2), axis=-1)/ds-1.
    curvature = np.linalg.norm(np.diff(rod[:, 0], n=2, axis=1), axis=-1)/ds**2
    np.savez(out/'state.npz', lead=rod[:, 0], tip=tip[:, 0], lock=locks[:, 0],
             motor=motors, control_tip=tip[:, 1], control_lock=locks[:, 1])
    checks = dict(finite=True, seated=bool(pos.max() >= depth-.12),
                  strain_ok=bool(np.abs(strain).max() < .09),
                  support_ok=bool(rod[:, :, 2:-1, 2].min() >= floor-.001))
    if mode == 0:
        delta = pos[109]-ctrl[109]
        checks.update(retained=bool(pos[109] > 6.25), no_clip_slips=bool(delta > 1.))
        third = ('Peak curvature', '1/mm', curvature.max(axis=1))
    elif mode == 1:
        delta = pos[83]-ctrl[83]
        checks.update(snap=bool(angle[:65].max() > 1.2 and angle[70] < .1),
                      catch_holds=bool(delta > 1.2 and pos[83] > 11.5),
                      released=bool(angle[98] > 1.36 and pos[-1] < -8.))
        third = ('Latch flex', 'mm', angle)
    else:
        delta = np.degrees(locks[-1, 1, 0]-angle[-1])
        checks.update(unassisted_open=bool(delta > 65.), clamped=bool(angle[-1] < .03 and pos[-1] > 3.45),
                      proof_pull=bool(pos[-1]-ctrl[-1] > .75),
                      slack_arch=bool(rod[80:, 0, :, 2].max(axis=1).min() > 3.))
        third = ('Bar angle', 'deg', np.degrees(angle))
    traces = [('Tip depth', 'mm', pos), ('Mount travel', 'mm', motors[:, 0, 0]-pos), third]
    metrics = dict(scene=scene, frames=144, fps=24, seed=42, substeps=steps, sweeps=ITERS,
                   device=DEVICE, warp_version=wp.__version__,
                   solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   checks=checks, max_abs_strain=float(np.max(np.abs(strain))),
                   control=['no retention clips', 'no catch shoulder', 'no closing fork'][mode],
                   control_difference=float(delta), control_unit='deg' if mode == 2 else 'mm',
                   traces=[dict(label=k, unit=u, values=a.astype(float).tolist()) for k, u, a in traces],
                   limitations='Guided translation only. PBD centerline with fixed strip roll, effective stiffness, '
                               'rigid port lands, reduced latch and hinge coordinates. No lead self-contact, '
                               'individual strand dynamics or calibrated insertion force.')
    if mode == 2:
        metrics.update(proof_pull_difference_mm=float(pos[-1]-ctrl[-1]),
                       peak_arch_height_mm=float(rod[80:, 0, :, 2].max()),
                       min_seated_arch_mm=float(rod[80:, 0, :, 2].max(axis=1).min()))
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    print(checks, metrics['max_abs_strain'], flush=True)
    if not all(checks.values()):
        raise RuntimeError('Physical acceptance test failed')


if __name__ == '__main__':
    solve(sys.argv[1], Path(sys.argv[2]))

"""Reproducible dry and coupled tests for the two-body bearing.

Run with python -m dynamic_duo.fem_multi_checks
"""
import json

import numpy as np

from .fem_multi import MultiFEM

EMPTY = np.empty((0, 3))
SIDES = 12
B = dict(axis=[0., 0., 0.], shaft_r=.005, bore_r=.0055, half_length=.014,
         axial_gap=.0005, collar_r=.010, hub_r=.012, bearing_dhat=.00030,
         bearing_k=3.e5, bearing_sides=SIDES)


def ring(r):
    phi = np.arange(SIDES) * (2 * np.pi / SIDES)
    return np.column_stack((np.zeros_like(phi), r * np.cos(phi), r * np.sin(phi)))


def bodies(mu=0., *, impulse_tol=0.):
    # Coaxial shell masses. The two sets of contact surfaces are generated
    # separately to exercise the analytic bearing and triangle/particle IPC.
    vertices, faces = [], []
    for radius, half in [(B['shaft_r'], .03), (B['hub_r'], B['half_length'])]:
        k = len(vertices)
        for s in (-1, 1):
            vertices.extend(ring(radius) + [s * half, 0., 0.])
        for i in range(SIDES):
            a, b = k + i, k + (i + 1) % SIDES
            faces.extend([(a, b, b + SIDES), (a, b + SIDES, a + SIDES)])
    return MultiFEM(vertices, faces, rotor_ids=np.arange(2 * SIDES, len(vertices)),
                    hull_mass=.95, rotor_mass=.077, radius=.001, bearing_mu=mu,
                    gravity=np.zeros(3), tol=2.e-8, max_iter=160, impulse_tol=impulse_tol, **B)


def momenta(f, delta):
    return np.array([np.einsum('i,ij->j', f.mass[f.owner == k], delta[f.owner == k]) for k in (0, 1)])


def normal_energy(f, translation, rotation):
    # Independent world-space virtual work check. Obtain all supporting
    # distances from cross products in the shaft's material coordinates.
    R = np.eye(3) + np.cross(rotation, np.eye(3)).T
    centers = f.rotor_com + f.rotor_A @ (f.axis - f.rotor_rest_center)
    H = np.linalg.inv(f.A)

    def points(radius, sign):
        local = ring(radius) + [sign * B['half_length'], 0., 0.]
        x = centers + (local @ f.rotor_A.T) @ R.T + translation
        return (x - f.com) @ H.T + f.rest_center - f.axis

    gaps = []
    for sign in (-1., 1.):
        v = points(B['bore_r'] / np.cos(np.pi / SIDES), sign)
        w = np.roll(v, -1, axis=0)
        rho = np.cross(v, w)[:, 0] / np.linalg.norm((v - w)[:, 1:], axis=1)
        flange = points(B['hub_r'] / np.cos(np.pi / SIDES), sign)
        gaps.extend((rho - B['shaft_r'], B['half_length'] + B['axial_gap'] - sign * flange[:, 0]))
    d = np.concatenate(gaps)
    assert d.min() > 0.
    d = d[d < B['bearing_dhat']]
    return -B['bearing_k'] / SIDES * (((d - B['bearing_dhat']) ** 2)
                                     * np.log(d / B['bearing_dhat'])).sum()


def impact():
    worst_balance, worst_gradient = 0., 0.
    min_axial, min_radial, min_cuts = np.inf, np.inf, np.inf
    for sign in (-1, 1):
        f = bodies()
        rotor = f.owner == 1
        f.v[rotor] = [sign * 1.4, .95, -.43]
        v0 = f.v.copy()
        dt = .002
        *_, s = f.step(EMPTY, EMPTY, .0001, dt, 40)
        assert s['converged'] and s['bearing_ccd_cuts'] and s['bearing_pairs'], s
        min_cuts = min(min_cuts, s['bearing_ccd_cuts'])
        min_radial = min(min_radial, s['radial_gap'])
        min_axial = min(min_axial, s['axial_gap'])
        assert 0. < min(min_axial, min_radial)
        assert s['bearing_force'][0] * sign < 0
        assert s['bearing_force'][1] < 0 and s['bearing_force'][2] > 0
        assert not f.contact.any()
        # Compare reactions against independent body momentum changes.
        impulses = momenta(f, f.v - v0)
        reactions = np.array([s['hull_bearing_force'], s['bearing_force']])
        err = np.linalg.norm(impulses - dt * reactions)
        worst_balance = max(worst_balance, err)
        assert np.linalg.norm(impulses.sum(0)) < 1.e-9 and err < 1.e-8, err
        assert np.linalg.norm(np.add(s['bearing_torque'], s['hull_bearing_torque'])) < 1.e-9
        for j, key in enumerate(('bearing_force', 'bearing_torque')):
            eps = [1.e-9, 1.e-7][j]
            grad = []
            for dx in eps * np.eye(3):
                offsets = np.zeros((2, 3))
                offsets[j] = dx
                grad.append((normal_energy(f, *offsets) - normal_energy(f, *-offsets)) / (2 * eps))
            rel = np.linalg.norm(np.add(grad, s[key])) / np.linalg.norm(s[key])
            worst_gradient = max(worst_gradient, rel)
            assert rel < 1.e-5, (rel, grad, s[key])
    return dict(min_axial_m=min_axial, min_radial_m=min_radial, min_ccd_cuts=min_cuts,
                worst_body_impulse_error=worst_balance, worst_relative_gradient_error=worst_gradient)


def spin(dt, mu, axial_force):
    f = bodies(mu)
    rotor = f.owner == 1
    f.v[rotor] = np.cross([20., 0., 0.], f.x[rotor])
    loads = np.zeros_like(f.x)
    loads[rotor, 0] = axial_force / rotor.sum()
    reactions, torques, gap = [], [], []
    for _ in range(round(.10 / dt)):
        *_, s = f.step(EMPTY, EMPTY, .0001, dt, 40, loads=loads)
        assert s['converged'] and min(s['axial_gap'], s['radial_gap']) > 0., s
        reactions.append(s['bearing_n'])
        torques.append(s['bearing_torque'][0])
        gap.append(min(s['axial_gap'], s['radial_gap']))
    x = f.x[rotor] - f.rotor_com
    omega = np.cross(x, f.v[rotor]).sum(0)[0] / (x[:, 1:] ** 2).sum()
    return dict(final_speed=omega, min_gap_m=min(gap), peak_load_N=max(reactions),
                mean_axial_torque=np.mean(torques))


def free_spin():
    speeds = []
    for dt in (.002, .001, .0005):
        r = spin(dt, 0., 0.)
        assert r['peak_load_N'] == 0. and r['mean_axial_torque'] == 0.
        speeds.append(r['final_speed'])
    # Backward Euler dissipates energy even without bearing friction.
    assert 18. < speeds[0] < speeds[1] < speeds[2] < 20., speeds
    dry = spin(.002, 0., 4.)
    loaded = spin(.002, .04, 4.)
    assert loaded['mean_axial_torque'] < 0. and loaded['final_speed'] < dry['final_speed']
    return dict(initial_speed=20., seconds=.10, speeds_h_2_1_half_ms=speeds,
                loaded_no_friction=dry, loaded_friction=loaded)


def fluid_contact():
    # Particle impacts the outside of the sleeve. Neither the bearing nor
    # the dry hull should react before the radial clearance closes.
    f = bodies()
    rotor = f.owner == 1
    a, b, c = f.x[f.faces[-1]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    p = ((a + b + c) / 3 + .0015 * n)[None]
    dt, mass = .002, .0001
    fn, ft, _, _, s = f.step(p, -n[None], mass, dt, 40)
    assert s['converged'] and s['min_gap'] > 0. and s['bearing_n'] == 0., s
    assert fn[0] @ n > 0. and not ft.any() and not f.contact[~rotor].any()
    dp = momenta(f, f.v)
    err = np.linalg.norm(dp[1] + dt * fn[0])
    assert err < 1.e-8 and np.linalg.norm(dp[0]) < 1.e-10
    return dict(sleeve_impulse_error=err, normal_N=float(fn[0] @ n), gap_m=s['min_gap'])


def impulse_convergence():
    # A small velocity update can leave a large force on the mesh after
    # particle refinement. Verify momentum independently from fluid impulses.
    dt = .002
    cases = []
    for threshold, budget in ((0., 80), (2.e-5, 80), (2.e-6, 80), (2.e-6, 2)):
        f = bodies(impulse_tol=threshold)
        f.tol, f.max_iter = .01, budget
        a, b, c = f.x[f.faces[-1]]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        p = np.tile((a + b + c) / 3 + .0015 * n, (8, 1))
        p[:, 0] += .0021 * np.arange(-3, 5)
        fn, ft, _, _, s = f.step(p, np.tile(-n, (8, 1)), .0001, dt, 40)
        err = np.linalg.norm(momenta(f, f.v).sum(0) + dt * (fn + ft).sum(0))
        assert abs(err - s['momentum_error']) < 1.e-9 and s['min_gap'] > 0.
        assert s['converged'] == (budget == 80), s
        if threshold:
            assert (err <= threshold) == s['converged']
        cases.append(dict(impulse_tol=threshold, max_iter=budget, newton=s['newton'],
                          impulse_error=err, converged=s['converged']))
    assert cases[0]['impulse_error'] > 10 * cases[1]['impulse_error']
    return cases


if __name__ == '__main__':
    print(json.dumps(dict(impact=impact(), spin=free_spin(), fluid_contact=fluid_contact(),
                          impulse_convergence=impulse_convergence()), indent=2))

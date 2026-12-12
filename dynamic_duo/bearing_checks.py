"""Geometry, angular measurement, motor and bearing contact regressions."""
from argparse import ArgumentParser
from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np

from . import bearing, scenes


def test_motor(c, geo):
    from scipy.spatial.transform import Rotation
    rest = geo['rest']
    ids = geo['prop_ids']
    hull = Rotation.from_rotvec([.41, -.12, .36]).as_matrix()
    translation = np.array([.027, .002, .004])
    torque = .73
    worst_force, worst_torque, worst_angle, worst_spin = 0., 0., 0., 0.
    previous = 0.
    gaps = []
    for theta in np.linspace(0., 4. * np.pi, 63):
        rotor = hull @ Rotation.from_rotvec([theta, 0., 0.]).as_matrix()
        center = translation + hull @ geo['axis']
        xyz = rest @ hull.T + translation
        xyz[ids] = (rest[ids] - geo['axis']) @ rotor.T + center
        velocity = np.cross([.8, -.13, .23], xyz) + [.042, .021, .013]
        velocity[ids] += np.cross(46. * hull[:, 0], xyz[ids] - center)
        fem = SimpleNamespace(x=xyz, v=velocity, A=hull, rotor_A=rotor)
        measured = bearing.angle(fem, previous)
        gaps.append(bearing.blade_clearances(c, geo, xyz, hull))
        worst_angle = max(worst_angle, abs(measured - theta))
        previous = measured
        worst_spin = max(worst_spin, abs(bearing.spin(fem, geo) - 46.))
        loads = bearing.motor_load(geo, xyz, torque)
        assert not loads[geo['hull_ids']].any() and not loads[geo['shaft_ids']].any()
        worst_force = max(worst_force, np.linalg.norm(loads.sum(0)))
        moment = np.cross(xyz - center, loads).sum(0)
        worst_torque = max(worst_torque, np.linalg.norm(moment - torque * hull[:, 0]))
    assert max(worst_force, worst_torque, worst_angle, worst_spin) < 1e-10
    minima = {k: min(row[k] for row in gaps) for k in gaps[0]}
    assert min(minima.values()) > 0.
    return dict(phase_error=worst_angle, speed_error=worst_spin,
                resultant=worst_force, torque_error=worst_torque, **minima)


def test_throttle(c, geo):
    """Check the smooth coast envelope independently of the coupled solve."""
    stall = c['motor_torque']
    times = [0., c['motor_start'], c['motor_end']]
    powered = [0., 0., stall]
    if c.get('coast_end', 0.):
        start, end = c['coast_start'], c['coast_end']
        times += [start, (start + end) / 2, end, end + c['h']]
        powered += [stall, stall * .5, 0., 0.]
    for spin in (0., 53., -4.):
        torque = [bearing.drive(c, t, spin) for t in times]
        np.testing.assert_allclose(torque, np.asarray(powered) - spin * c['motor_drag'], atol=1.e-12)
    return dict(times=times, stall_moments=powered)


def test_geometry(c, geo):
    x = geo['rest']
    faces = geo['faces']
    groups = [geo['shaft_ids'].ravel(), geo['sleeve_ids'].ravel()]
    if len(geo['fin_ids']):
        groups.append(geo['fin_ids'])
    for group in groups:
        tri = faces[np.isin(faces, group).all(1)]
        edges = np.stack([tri.ravel(), np.roll(tri, 1, axis=1).ravel()], axis=1)
        _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert count.min() == count.max() == 2
        assert len(np.unique(edges, axis=0)) == len(edges)
        a, b, d = x[tri].transpose(1, 0, 2)
        volume = np.sum(np.cross(b - a, d - a) * a) / 6.
        assert volume > 0.
    bore = x[geo['sleeve_ids'][2]] - geo['axis']
    face_centers = .5 * (bore + np.roll(bore, 1, axis=0))
    gap = np.linalg.norm(face_centers[:, 1:], axis=1) - c['shaft_r']
    np.testing.assert_allclose(gap, c['bore_r'] - c['shaft_r'], atol=1.e-12)
    for sleeve, flange in [(0, 1), (1, 4)]:
        delta = x[geo['sleeve_ids'][sleeve]] - x[geo['shaft_ids'][flange]]
        np.testing.assert_allclose(np.abs(delta[:, 0]), c['axial_gap'], atol=1.e-12)
    x_support = x[geo['shaft_ids'][5:], 0].min() - geo['axis'][0]
    assert x_support > c['half_length'] + c['axial_gap']
    water = bearing.water(c, geo)
    assert np.all(water > c['lower']) and np.all(water < c['upper'])
    return dict(vertices=len(x), triangles=len(faces), particles=len(water),
                radial_clearance=float(gap.min()), axial_clearance=c['axial_gap'])


def test_dry(c, geo):
    """Accelerate the rotor and load both flanges without surrounding water."""
    fem = bearing.build_solver(c, geo)
    for i, key in enumerate(['hull_mass', 'rotor_mass']):
        np.testing.assert_allclose(fem.mass[fem.owner == i].sum(), c[key], atol=1.e-12)
    z = np.zeros((0, 3))
    axial = []
    radial = []
    reactions = []
    p = geo['prop_ids']
    spin0 = bearing.spin(fem, geo)
    assert abs(spin0) < 1e-12
    for j in range(36):
        loads = bearing.motor_load(geo, fem.x, .022)
        sign = 1. if j < 18 else -1.
        loads[p] += np.array([sign, 0., -.35]) / len(p)
        *_, stats = fem.step(z, z, c['density'] * c['spacing']**3, c['h'],
                             c['substeps'], loads=loads)
        axial.append(stats['axial_gap'])
        radial.append(stats['radial_gap'])
        reactions.append(stats['bearing_force'][0])
        assert stats['bearing_balance'] < 1.e-7
    assert min(axial) > 0 and min(radial) > 0
    assert min(reactions) < -.1 and max(reactions) > .1
    omega = bearing.spin(fem, geo)
    assert omega > 0.
    return dict(min_axial=min(axial), min_radial=min(radial), omega=omega,
                min_reaction=min(reactions), max_reaction=max(reactions))


def check_frames(c, geo, run, count=None):
    """Verify blade clearance, motion and impulse balance on the saved states."""
    minima = {}
    with np.load(run / 'static.npz') as static:
        mass = static['vertex_mass']
    count = c['frames'] if count is None else count
    assert 1 < count <= c['frames']
    schedule = scenes.schedule(c)
    nsteps = int(schedule[count - 1])
    steps = list(map(json.loads, (run / 'steps.jsonl').read_text().splitlines()[:nsteps]))
    assert len(steps) == nsteps
    assert [s['step'] for s in steps] == list(range(1, nsteps + 1))
    contact = np.array([s['contact_N'] for s in steps])
    loads = contact - mass.sum() * np.array([0., 0., 9.81])
    impulse = np.vstack([np.zeros(3), c['h'] * np.cumsum(loads, axis=0)])
    peak_impulse_error = 0.
    peak_phase_error = 0.
    angles = []
    max_step_error = np.max([s['momentum_error'] for s in steps])
    if c.get('impulse_tol'):
        assert max_step_error <= c['impulse_tol']
    assert all(s['converged'] for s in steps)
    assert all(min(s['axial_gap'], s['radial_gap'], s['min_gap'], *s['gap_to_tank']) > 0 for s in steps)
    spins = [0.] + [s['omega'] for s in steps[:-1]]
    applied = [bearing.drive(c, s['step']*c['h'], w) for s, w in zip(steps, spins)]
    np.testing.assert_allclose(applied, [s['motor_torque'] for s in steps], atol=1.e-12, rtol=0.)
    for i in range(count):
        with np.load(run / 'frames' / f'{i:05d}.npz') as frame:
            k = int(frame['step'])
            assert k == schedule[i]
            assert float(frame['t']) == k * c['h']
            assert not frame['pinned'].any()
            gaps = bearing.blade_clearances(c, geo, frame['fem'], frame['A'])
            for key, value in gaps.items():
                assert value > 0., f'{key} lost on frame {i}'
                minima[key] = min(minima.get(key, np.inf), value)
            # Reconstruct the relative phase from the outer rim, independently
            # of the logged affine matrices of the rotor.
            ring = frame['fem'][geo['sleeve_ids'][0]]
            local = (ring - ring.mean(0)) @ np.linalg.inv(frame['A']).T
            phase = np.arctan2(local[0, 2] - local[3, 1], local[0, 1] + local[3, 2])
            angles.append(float(frame['theta']))
            error = (phase - float(frame['theta']) + np.pi) % (2. * np.pi) - np.pi
            peak_phase_error = max(peak_phase_error, abs(error))
            velocity = frame['fem_v']
            delta = mass @ velocity - impulse[k]
            peak_impulse_error = max(peak_impulse_error, np.linalg.norm(delta))
            if k:
                np.testing.assert_allclose(delta, steps[k - 1]['impulse_error'], atol=1.e-10)
    assert peak_phase_error < 1.e-10
    advances = np.abs(np.diff(angles))
    return dict(frames=count, steps=nsteps, max_step_error=max_step_error,
                peak_phase_error=peak_phase_error, peak_impulse_error=peak_impulse_error,
                max_degrees_per_sample=float(np.degrees(advances.max())),
                ambiguous_samples=int(np.count_nonzero(advances >= np.pi / c['blade_count'])),
                **minima)


def main():
    parser = ArgumentParser()
    parser.add_argument('--static-only', action='store_true')
    parser.add_argument('--run', type=Path, help='Use the saved settings and verify every frame')
    parser.add_argument('--count', type=int, help='Verify only the first N recorded frames')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    c = scenes.finalize(bearing.settings()) if not args.run else json.loads(
        (args.run / 'config.json').read_text())
    geo = bearing.geometry(c)
    checks = [test_geometry, test_motor, test_throttle]
    if not args.static_only:
        checks.append(test_dry)
    report = {check.__name__: check(c, geo) for check in checks}
    if args.run:
        with np.load(args.run / 'static.npz') as saved:
            for key in ['rest', 'faces', 'prop_ids', 'sleeve_ids', 'blade_ids', 'shaft_ids']:
                np.testing.assert_allclose(geo[key], saved[key], atol=1.e-12)
        report['frame_clearance'] = check_frames(c, geo, args.run, args.count)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            print(result, file=stream)
    print(result)


if __name__ == '__main__':
    main()

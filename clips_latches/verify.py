"""Validate the provenance, time histories and controls in one metrics file."""
import hashlib
import json
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder):
    m = json.loads((folder/'metrics.json').read_text())
    scene = m['scene']
    index = ('cableclip', 'buckle', 'battery').index(scene)
    require(m['frames'] == 144 and m['fps'] == 24 and m['substeps'] == 2048, 'Timing mismatch')
    require(m['device'] == 'cuda:0' and m['warp_version'] == '1.6.2', 'Unexpected runtime')
    digest = hashlib.sha256(Path(__file__).with_name('solve.py').read_bytes()).hexdigest()
    require(m['solver_sha256'] == digest, 'Different solve.py revision')
    require(m['seed'] == 0 and bool(m['limitations']), 'Missing model information')
    checks = m['checks']
    required = {'finite', 'bounded_penetration', 'unloaded', 'friction_changes_motion',
                'bent_on_entry', 'snapped', 'under_load', 'seated'}
    required.update({'trapped','unrestrained_lifts','relaxed'} if index == 0 else
                    {'retained','no_lip_slips','squeeze_contact','no_squeeze_retained','released'})
    require(required <= checks.keys(), 'Incomplete checks')
    for key, value in checks.items():
        require(value is True, 'Failed solver check '+key)

    traces = m['traces']
    require(len(traces) == 3, 'Expected three traces')
    for trace, unit in zip(traces, ['deg' if index == 2 else 'mm', 'mm', 'N']):
        require(trace['unit'] == unit and trace['label'], 'Trace metadata')
        a = trace['values']
        require(len(a) == 144 and all(type(v) in (float,int) and math.isfinite(v) for v in a),
                'Bad samples for '+trace['label'])
    travel, bend, load = [t['values'] for t in traces]
    if index == 2:
        travel = [-53*math.radians(v) for v in travel]
    if index == 0:
        bend = [v/2 for v in bend]
    peak = max(bend[:62])
    nominal = m['nominal']
    free, held = m['lip_removed'], m['no_pull_or_release']
    require(len(m['stiffness_sweep']) == 27, 'Missing parameter sweep')
    for control in [nominal,free,held,m['frictionless'],*m['stiffness_sweep']]:
        require(all(math.isfinite(v) for v in control.values()), 'Invalid summary')
    test = 105 if index == 0 else 88
    for key, value in [('entry_max_bend_mm',peak), ('test_travel_mm',travel[test]),
                       ('end_travel_mm',travel[-1])]:
        require(abs(nominal[key]-value) < .0001, 'Inconsistent '+key)
    require(peak > (1.5,2.8,1.5)[index] and abs(bend[66]) < .12, 'No snap back')
    require(0 < nominal['peak_penetration_mm'] < .24, 'Contact resolution')
    require(free['entry_peak_normal_N'] == 0 and free['entry_max_bend_mm'] == 0, 'Free control')
    require(nominal['entry_peak_normal_N'] > m['frictionless']['entry_peak_normal_N'],
            'No insertion force contrast')
    if index == 0:
        require(5.5 < travel[66] < 6 and 6.4 < travel[test] < 7.6, 'Cable capture')
        require(free['test_travel_mm'] > 8 > travel[test] > held['test_travel_mm']+1,
                'Pull comparison')
        require(load[test] > .65 and abs(load[-1]) < .1 and travel[-1] < 6, 'Relaxation')
    else:
        require(travel[62] > -.25 and -1 < travel[test] < -.4 and load[test] < -1,
                'Loaded shoulder')
        require(free['test_travel_mm'] < -1.75 and held['end_travel_mm'] > -1.3,
                'Retention controls')
        require(max(bend[90:115]) > (3.2 if index == 1 else 1.8) and travel[-1] < -16
                and abs(bend[-1]) < .1, 'Release')
    print(f'{scene} passed | entry flex {peak:.3f} mm per arm | '
          f'frame {test} drive {load[test]:.3f} N | final travel {travel[-1]:.3f} mm')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))

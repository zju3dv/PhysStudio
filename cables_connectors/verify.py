"""Offline audit of a cables metrics.json. No CUDA or Blender dependency."""
from pathlib import Path
import hashlib
import json
import math
import sys


def require(test, detail):
    if not test:
        raise ValueError(detail)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def verify(out):
    m = json.loads((out/'metrics.json').read_text())
    scene = m['scene']
    require(scene in ('usbc', 'ethernet', 'ribbon'), 'Unknown scene')
    require((m['frames'], m['fps'], m['substeps'], m['sweeps'], m['seed']) ==
            (144, 24, 48 if scene == 'ribbon' else 32, 14, 42), 'Sampling or integration mismatch')
    require(m['device'] == 'cuda:0' and m['warp_version'] == '1.6.2', 'Unexpected physics backend')
    digest = m['solver_sha256']
    require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Bad source digest')
    source = Path(__file__).with_name('solve.py')
    if source.exists():
        require(digest == hashlib.sha256(source.read_bytes()).hexdigest(), 'Local solver differs from cache')
    require(isinstance(m['limitations'], str) and m['limitations'].strip(), 'Missing assumptions')
    require(number(m['max_abs_strain']) and 0 <= m['max_abs_strain'] < .09, 'Excessive length error')
    checks = m['checks']
    required = {'finite', 'seated', 'support_ok', 'strain_ok'}
    required.update({'usbc': {'retained', 'no_clip_slips'},
                     'ethernet': {'snap', 'catch_holds', 'released'},
                     'ribbon': {'unassisted_open', 'clamped', 'slack_arch', 'proof_pull'}}[scene])
    require(required.issubset(checks), 'Incomplete physical checks')
    for name, passed in checks.items():
        require(passed is True, 'Failed check '+name)
    traces = m['traces']
    expected = [('Tip depth', 'mm'), ('Mount travel', 'mm'),
                {'usbc': ('Peak curvature', '1/mm'), 'ethernet': ('Latch flex', 'mm'),
                 'ribbon': ('Bar angle', 'deg')}[scene]]
    require([(t['label'], t['unit']) for t in traces] == expected, 'Unexpected traces')
    for t in traces:
        require(len(t['values']) == 144 and all(number(v) for v in t['values']), t['label'])
    x, stroke, signal = (t['values'] for t in traces)
    depth, minimum, units, comparison = {
        'usbc': (6.45, 1., 'mm', 'no retention clips'),
        'ethernet': (13.2, 1.2, 'mm', 'no catch shoulder'),
        'ribbon': (3.6, 65., 'deg', 'no closing fork')
    }[scene]
    delta = m['control_difference']
    require(m['control_unit'] == units and m['control'] == comparison, 'Unexpected control')
    require(number(delta) and delta > minimum, 'Insufficient control separation')
    require(x[0] < -6 and depth-.12 <= max(x) < depth+.001, 'Approach or hard stop failed')
    require(max(stroke) > .2 and max(map(abs, stroke)) < 3., 'Mount travel out of bounds')
    if scene == 'usbc':
        require(min(x[88:]) > 6.25 and stroke[109] < -1., 'USB proof load failed')
        require(min(signal) >= 0 and max(signal) > min(signal), 'Missing curvature response')
    elif scene == 'ethernet':
        require(max(signal[40:65]) > 1.2 and signal[70] < .1, 'No snap recovery')
        require(x[83] > 11.5 and stroke[83] < -1., 'No axial catch')
        require(signal[98] > 1.36 and x[-1] < -8. and signal[-1] < .1, 'Release failed')
    else:
        require(min(signal[:81]) > 70. and max(signal[120:]) < 1., 'Incorrect lock sequence')
        require(min(x[81:]) > 3.45, 'Lead withdrawn during closure')
        arch = m['min_seated_arch_mm']
        require(number(arch) and arch > 3., 'Insufficient seated arch')
        pull = m['proof_pull_difference_mm']
        require(number(pull) and pull > .75 and stroke[-1] < -.8, 'No retention on proof pull')
    print(f'{scene} PASS | 144 frames | {comparison} difference {delta:.3f} {units} | '
          f'max length error {100*m["max_abs_strain"]:.2f}%')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python verify.py ABS_OUT')
    verify(Path(sys.argv[1]))

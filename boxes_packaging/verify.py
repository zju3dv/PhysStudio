"""Check a single completed solve from its metrics, without CUDA or Blender."""
from pathlib import Path
import sys
import json
import math
import re


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(directory):
    data = json.loads((directory/'metrics.json').read_text())
    scene = data['scene']
    require(scene in ('carton','pizza','unbox'), 'Unknown scene')
    require(data['frames'] == 144 and data['fps'] == 24, 'Incorrect duration')
    require(data['device'] == 'cuda:0' and data['warp_version'] == '1.6.2', 'Unexpected backend')
    require(data['substeps'] == 64 and data['seed'] == 731, 'Unexpected solve settings')
    require(re.fullmatch('[0-9a-f]{64}',data['solver_sha256']), 'Missing solver digest')
    require(bool(data['limitations'].strip()), 'Missing limitations')
    checks = data['checks']
    require(checks['finite'] is True, 'Nonfinite simulation')
    require(2 <= len(data['traces']) <= 3, 'Invalid number of traces')
    series = {}
    for trace in data['traces']:
        values = trace['values']
        require(trace['label'] and trace['unit'] and len(values)==144, 'Invalid trace')
        require(all(type(v) in (int,float) and math.isfinite(v) for v in values), 'Invalid measurement')
        require(trace['label'] not in series, 'Repeated metric')
        series[trace['label']] = values
    if scene == 'carton':
        require(all(-1 <= a <= 94 for values in series.values() for a in values), 'Invalid folding range')
        require(all(abs(a-90)<3 for a in checks['final_degrees']), 'Box did not close')
        require(checks['max_compression_mm'] < 1., 'Excessive overlap')
        require(checks['retained_set_deg'] > 75 and checks['elastic_dust_deg'] < 15, 'Missing plastic set')
        crossing = [next(i for i,x in enumerate(series[k]) if x>45)
                    for k in ('End walls','Dust fold','Top fold')]
        require(crossing[0]<crossing[1]<crossing[2], 'Wrong forming sequence')
    elif scene == 'pizza':
        require(0 < checks['capture_frame'] < 122, 'Tongue missed the keeper')
        require(checks['peak_flex_deg']>3 and checks['max_insertion_mm']>=22, 'No guide engagement')
        require(abs(checks['latched_deg'])<2 and checks['free_deg']>10, 'Missing latch response')
        require(series['Insertion'][-1]>20, 'Lid sprang out')
        require(min(series['Lid angle']) > -1 and max(map(abs,series['Lid angle'][124:])) < 2,
                'Invalid angle at the stop or rebound after venting')
    else:
        require(checks['irreversible'] and checks['bonded_at_start']==57
                and checks['bonded_at_end']==0, 'Incomplete peel')
        require(65<=checks['release_frame']<=116, 'Unexpected release time')
        require(checks['taped_deg_at_1s']<6 and checks['untaped_deg_at_1s']>100, 'Weak adhesive restraint')
        require(all(100<x<180 for x in checks['final_degrees']), 'Insufficient flap opening')
        require(0<=checks['max_abs_strain']<.18, 'Excessive tape strain')
        release = checks['release_frame']
        for name in ('Outer flaps','Inner flaps'):
            require(max(series[name][:release]) < 6, 'Opened before tape release')
            require(all(-1 <= a <= 180 for a in series[name]), 'Invalid flap rotation')
        length = series['Released length']
        require(length[0] == 0 and length[release] == length[-1] == 252, 'Inconsistent peel length')
        require(len(set(length))>=25 and all(b>=a for a,b in zip(length,length[1:])), 'No advancing front')
    print(scene, 'passed', data['solver_sha256'][:12], checks)


if __name__ == '__main__':
    verify(Path(sys.argv[1]))

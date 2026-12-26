"""Check a single cached run from its metrics, with no Warp or Blender dependency."""
import json
import math
import re
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def series(record):
    require(isinstance(record.get('label'),str) and record['label'].strip(), 'Missing metric label')
    require(isinstance(record.get('unit'),str), 'Missing unit')
    values = record['values']
    require(len(values)==144 and all(type(v) in (int,float) and math.isfinite(v) for v in values),
            'Expected 144 finite samples for '+record['label'])
    return values


def verify(root):
    info = json.loads((root/'metrics.json').read_text())
    scene = info['scene']
    require(scene in ('ziplock','zipper','snack'), 'Unknown scene')
    require(info['frames']==144 and info['fps']==24, 'Incorrect timing')
    require(info['device']=='cuda:0' and info['warp']=='1.6.2', 'Unexpected compute configuration')
    require(info['seed']==7481 and info['substeps']>0, 'Unknown seed or integration rate')
    require(re.fullmatch('[a-f0-9]{64}',info['solver_sha256']), 'Missing solver digest')
    require(info['limitations'] and info['checks']['finite'] is True, 'Invalid run')
    require(len(info['traces'])==3, 'Missing observable')
    primary, second, third = map(series,info['traces'])
    control = series(info['stationary_control'])
    require(info['traces'][0]['label']==info['stationary_control']['label'], 'Mismatched control')
    span = max(primary)-min(primary)
    drift = max(control)-min(control)
    separation = max(abs(a-b) for a,b in zip(primary,control))
    for key,value in [('unloaded_change',drift),('response',span),('control_separation',separation)]:
        require(math.isclose(info['checks'][key],value,abs_tol=1e-5),'Inconsistent '+key)
    require(drift<=1 and separation>=15 and control[0]==primary[0], 'Poor separation from control')
    if scene=='ziplock':
        require(primary[0]>=95 and min(primary)<60 and max(second)>10, 'Seal did not open')
        require(primary[72]<75 and primary[143]>95, 'Seal closed before nip or failed to close')
        require(primary[117]-primary[85]>20 and max(third)>.15, 'No progressive snap closure')
    elif scene=='zipper':
        require(primary[0]-min(primary)>30 and primary[-1]-min(primary)>30, 'Incomplete stroke')
        require(abs(primary[0]-primary[-1])<=2 and primary[70]<primary[36]<primary[0],
                'Unexpected slider response')
        require(info['checks']['min_pitch_mm']>2.5 and max(second)-min(second)>7,
                'Tooth registration or separation failed')
    else:
        steps = [b-a for a,b in zip(primary,primary[1:])]
        require(info['checks']['irreversible'] and min(steps)>=0, 'Healing detected')
        require(primary[0]==3 and primary[-1]>38 and second[-1]>4, 'Incomplete opening')
        require(max(steps)<10 and sum(i>0 for i in steps)>=15 and primary[90]>primary[40]+8,
                'Tear ran ahead of the tab')
    print(scene,'PASS',info['solver_sha256'][:12],'response',round(span,3),'stationary drift',round(drift,3))


if __name__ == '__main__':
    verify(Path(sys.argv[1]))

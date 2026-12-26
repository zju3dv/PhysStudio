"""Audit one office solver report. Requires only the Python standard library."""
import hashlib
import json
import math
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def verify(d):
    name = d['scene']
    require((d['frames'],d['fps'])==(144,24),'Unexpected timing')
    require(d['device']=='cuda:0' and d['warp']=='1.6.2','Unexpected backend')
    require(d['seed']==7241 and d['substeps']>0,'Invalid configuration')
    require(bool(d['limitations']),'Missing assumptions')
    require(len(d['traces'])==3,'Expected three instrument channels')
    for t in d['traces']:
        require(t['label'] and t['unit'] and len(t['values'])==144 and
                all(map(finite,t['values'])),'Invalid trace')
    a,b,c = [t['values'] for t in d['traces']]
    m = d['checks']
    require(m['finite'] is True and all(finite(x) for k,x in m.items() if k!='finite'),
            'Nonfinite state or check')
    if name=='stapler':
        require(a[0]>13 and abs(a[-1]-1.81)<.02,'Crown seating')
        require(b[0]<.01 and 6<b[-1]<9 and abs(b[-1]-m['final_inward_mm'])<.001,'Leg closure')
        require(m['max_segment_strain']<.06 and -.9<m['tip_height_mm']<=-.15,'Rod or die contact')
        require(m['elastic_control_plastic_deg']==0 and 65<c[-1]<190,'Plastic retention')
    elif name=='paperclip':
        require(max(a)>a[0]+.5 and a[-1]>=2.58,'Insufficient jaw opening')
        require(b[0]<.01 and min(b[96:101])>0,'Missing gripping load')
        require(7.5<c[-1]<8.2 and abs(m['frictionless_pull_mm'])<.01,'Friction control')
        require(abs(c[-1]-m['card_pull_mm'])<.001 and m['max_deflection_mm']<4.,'Excess wire motion')
    elif name=='stamp':
        require(max(a)>1 and a[0]==a[-1]==0 and m['release_N']==0,'Press and release')
        require(.3<max(b)<1.12 and b[-1]<.001,'Elastomer recovery')
        require(c[0]==0 and all(y>=x-.001 for x,y in zip(c,c[1:])),'Ink loss')
        require(.55*m['carved_mm2']<c[-1]<=m['carved_mm2']+.1 and
                m['clearance_control_ink']==0,'Ink transfer control')
    else:
        raise ValueError(name)
    source = Path(__file__).with_name("solve.py")
    require(len(d['solver_sha256'])==64,'Missing solver identity')
    if source.is_file():
        require(hashlib.sha256(source.read_bytes()).hexdigest()==d['solver_sha256'],
                'Report corresponds to another revision of solve.py')
    print('PASS',name,json.dumps(m,sort_keys=True))


if __name__=='__main__':
    verify(json.loads((Path(sys.argv[1])/'metrics.json').read_text()))

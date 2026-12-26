"""Offline checks on one fitting run. No Warp, Blender or trajectory required."""
import hashlib
import json
import math
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(number):
    return type(number) in (int,float) and math.isfinite(number)


def verify(folder):
    d = json.loads((folder/'metrics.json').read_text())
    scene = d['scene']
    limits = {
        # minimum travel, minimum peak strain, minimum recovery,
        # installed edge height interval, final lip reach or inner diameter.
        'casefit': (12,1,1,(-1.5,-.5),(1.25,2.2)),
        'earbud': (4,25,12,(.1,.85),(4.9,5.1)),
        'oring': (11,22,13,(.2,1.5),(18.25,18.85)),
    }
    travel,peak,recovery,height,size = limits[scene]
    require((d['frames'],d['fps'])==(144,24),'Invalid frame count or rate')
    require(d['device']=='cuda:0' and d['warp']=='1.6.2','Unexpected backend')
    require(d['substeps']>0 and d['sweeps']>0 and isinstance(d['seed'],int),'Missing solver parameters')
    require(d['limitations'].strip(),'Missing assumptions')
    digest = hashlib.sha256(Path(__file__).with_name('solve.py').read_bytes()).hexdigest()
    require(digest==d['solver_sha256'],'Metrics belong to a different solver revision')
    checks = d['checks']
    for name in ('finite','driven_exceeds_control','contact_detected'):
        require(checks[name] is True,name)
    require(all(isinstance(x,bool) or finite(x) for x in checks.values()),'Nonfinite check')
    require(checks['mean_travel_mm']>travel,'Insufficient travel')
    require(0<=checks['unloaded_drift_mm']<.1,'Held tool drift')
    traces = d['traces']
    require(len(traces)==3,'Missing trace')
    labels = ['Hoop strain','Edge height',dict(casefit='Lip reach',earbud='Bore diameter',
                                             oring='Inner diameter')[scene]]
    for record,label,unit in zip(traces,labels,('%','mm','mm')):
        require(record['label']==label and record['unit']==unit,'Trace metadata')
        require(len(record['values'])==144 and all(map(finite,record['values'])),label)
    hoop,z,span = [t['values'] for t in traces]
    require(peak<max(hoop)<80 and max(hoop)-hoop[-1]>recovery,'Insufficient expansion or recovery')
    require(12<hoop.index(max(hoop))<126,'Unexpected peak time')
    require(height[0]<z[-1]<height[1] and size[0]<span[-1]<size[1],'Seating geometry')
    require(z[0]-z[-1]>travel,'Incomplete fitting')
    for series in (z,span,hoop):
        require(max(series[-8:])-min(series[-8:])<.08,'Unsettled at end')
    for name,value in [('peak_hoop_pct',max(hoop)),('release_pct_points',max(hoop)-hoop[-1]),
                       ('final_edge_z_mm',z[-1])]:
        require(abs(checks[name]-value)<1e-4,'Inconsistent '+name)
    print(f"{scene} passed | peak {max(hoop):.2f}% at frame {hoop.index(max(hoop))} | "
          f"retained {hoop[-1]:.2f}% | {labels[-1]} {span[-1]:.3f} mm")


if __name__=='__main__':
    verify(Path(sys.argv[1]))

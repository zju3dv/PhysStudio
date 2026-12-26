"""Read-only checks on a completed run. Pass --metrics-only for copied logs."""
import json
from pathlib import Path
import sys
import numpy as np
from model import N, FRAMES, FPS, LENGTH, SCENES, radius, pose

def check(folder, metrics_only=False):
    root=Path(folder)
    doc=json.loads((root/'metrics.json').read_text())
    sc=SCENES.index(doc['scene'])
    L=LENGTH[sc]
    cfg=doc['config']
    hist=doc['history']
    assert len(hist)==FRAMES and doc['fps']==FPS and doc['grid']==N
    assert [row['frame'] for row in hist]==list(range(FRAMES))
    for key in ('merges','in_mm3','out_mm3','wiped_bead_mm3'):
        assert np.min(np.diff([row[key] for row in hist]))>=-1.e-7,key
    if not cfg['WIPE'] or sc==0:
        assert hist[-1]['wiped_bead_mm3']==0.
    if not cfg['MERGE']:
        assert hist[-1]['merges']==0
    if not cfg['GRAVITY']:
        assert max(row['moving'] for row in hist)==0
    area=np.full((N,1),(L/N)**2)
    if sc==0:
        for j in range(N):
            z=(j+.5)*L/N
            area[j]*=radius(z)/32*np.hypot(1,(radius(z+.1)-radius(z-.1))*5)
    for row in hist:
        i=row['frame']
        assert np.isfinite(list(row.values())).all()
        mass=row['beads_mm3']+row['film_mm3']+row['out_mm3']
        err=abs(row['in_mm3']-mass)/max(1.e-9,row['in_mm3'])
        assert err<.002 and abs(err-row['relative_mass_error'])<1.e-10
        if metrics_only:
            continue
        with np.load(root/f'{i:04d}.npz') as data:
            h,a,ids=data['film'],data['beads'],data['ids']
            assert h.shape==(N,N) and a.shape==(len(ids),4)
            assert np.isfinite(a).all() and np.isfinite(h).all()
            assert (h>=0).all() and (a[:,2]>0).all()
            assert len(np.unique(ids))==len(ids)==row['beads']
            assert (np.abs(a[:,:2])<=L/2+1.e-4).all()
            assert np.isclose((h*area).sum(),row['film_mm3'],rtol=5.e-6)
            assert np.isclose(a[:,2].sum(dtype=np.float64),row['beads_mm3'])
            assert np.isclose(h.max(),row['max_h_mm'])
            t=float(data['time'])
            assert np.isclose(t,(i+1)/FPS-doc['dt'])
            if cfg['WIPE']:
                assert np.allclose(data['pose'],pose(doc['scene'],t))
    print(doc['scene'], 'frames',len(hist),'max imbalance',max(d['relative_mass_error'] for d in hist),
          'peak depth mm',max(d['max_h_mm'] for d in hist),'merges',hist[-1]['merges'],
          'wiped bead volume mm3',hist[-1]['wiped_bead_mm3'])

if __name__=='__main__':
    check(sys.argv[1], '--metrics-only' in sys.argv[2:])

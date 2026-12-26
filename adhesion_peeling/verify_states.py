"""Inspect stored states without re-running dynamics. Pass an output directory."""
import sys
import json
from pathlib import Path
import numpy as np

def audit(folder):
    folder=Path(folder)
    d=np.load(folder/'states.npz')
    m=json.loads((folder/'metrics.json').read_text())
    p=d['xyz']
    b=d['bond']
    g=d['damage']
    f=d['front']
    assert np.isfinite(p).all() and p.shape==(144,*m['grid'],3)
    assert np.isin(b,[-1,0,1,2]).all() and g.min()>=0 and g.max()<=1
    assert (np.diff(b==2,axis=0)&(b[1:]==2)).sum()==0
    assert ((b[:-1]==-1)&(b[1:]!=-1)).sum()==0
    assert np.array_equal((f>0).sum((1,2)),m['front_samples'])
    area=np.array(m['stuck_mm2'])
    roll=np.array(m['roll_mm2'])
    assert np.all(area+roll<=m['rest_area_mm2']+1.e-5)
    kind=m['scene']
    print(kind,'attached area samples, mm^2',area[[0,36,72,108,143]].round(1))
    print('max movement, mm/frame',round(float(np.linalg.norm(np.diff(p,axis=0),axis=-1).max()),3))
    print('absolute strain 99th percentile',m['abs_strain_p99'])
    print('minimum support gap, mm',m['min_support_gap_mm'])
    if kind=='protector':
        assert np.all(np.diff(area)<=0)
        free=np.flatnonzero(area==0)
        print('first fully released frame',int(free[0]) if free.size else 'none')
    if kind=='tape':
        c=d['drive'][:,1]
        gap=np.hypot(p[...,0]-c[:,0,None,None],p[...,2]-c[:,2,None,None])-47.
        assert gap.min()>-.001
        print('outer winding area samples, mm^2',roll[[0,36,72,108,143]].round(1))
        print('largest single-frame winding loss, mm^2',-np.diff(roll).min())
    if kind=='label':
        gap=np.hypot(p[...,0],p[...,2])-41.
        print('smallest floor clearance, mm',float(p[...,1].min()+68))
        print('final edge lift range, mm',gap[-1,-1].min(),gap[-1,-1].max())
        print('spent bond count',int((b[-1]==-1).sum()))
    if kind!='protector':
        load=d['pressure'][1:]
        assert np.all(load[(b[1:]==1)&(b[:-1]==0)]>0)

if __name__=='__main__':
    for path in sys.argv[1:]:audit(path)

"""Audit stored trajectories and optional final movies, independent of simulation."""
import sys, json, hashlib
from pathlib import Path
import numpy as np

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check(root):
    case=root.name
    assert case in ('soak','roller')
    m=json.loads((root/'check.json').read_text())
    source=Path(__file__).resolve().parent
    assert digest(source/'solve.py')==m['source']
    p=root/'motion.npz'
    d=np.load(p)
    for k in d.files:assert np.isfinite(d[k]).all()
    x,y,bottom,top=np.moveaxis(d['nodes'].astype(float),-1,0)
    h=top-bottom
    L=d['ledger']
    jets=d['flux']
    hits=d['impacts']
    wet=d['wet']
    A,B,r,tx,floor=d['basin']
    length,width=d['size']
    assert h.shape==(192,41,25) and L.shape==(192,9)
    assert np.allclose(np.arange(192)/24,L[:,0])
    assert np.array_equal(np.loadtxt(root/'ledger.csv',skiprows=1,delimiter=','),L)
    assert (L[:,1:8]>=0).all()
    assert h.min()>.79 and h.max()<4.0001
    assert np.diff(x,axis=1).min()>0 and np.diff(y,axis=2).min()>0
    assert np.min(bottom-floor)>-1.e-5
    weights=np.full((41,25),length*width/(40*24))
    weights[[0,-1]]*=.5
    weights[:,[0,-1]]*=.5
    assert np.max(abs(np.sum(weights*h,axis=(1,2))-L[:,5]))<.0001
    assert np.max(abs(h.min(axis=(1,2))-L[:,6]))<.00001
    residual=np.max(abs(L[:,1:4].sum(axis=1)-m['initial_ml']))
    flying=np.bincount(jets[:,0].astype(int),weights=jets[:,8],minlength=192)
    assert residual < 1.e-9 and np.max(abs(flying-L[:,3]))<1.e-10
    assert (wet>=0).all() and (wet<1.001).all()
    opaque=np.sum(wet*.79*3.82*weights,axis=(1,2))
    assert (L[:,2]-opaque).min()>-.0001 and (L[:,2]-opaque).max()<.2
    assert (hits[:,3]>0).all() and (jets[:,8]>0).all()
    assert np.diff(hits[:,0]).min()>=0
    freeboard=(1.881 if case=='roller' else 4.52)-L[:,4].max()
    clearance=np.minimum(A-abs(hits[:,1]-tx),B-abs(hits[:,2])).min()
    assert freeboard>.2 and clearance>r
    assert (h[-1]>3.99).all()
    waterline=L[:,4,None,None]
    displaced=np.sum(np.clip(waterline-bottom,0,h)*weights,axis=(1,2))
    mismatch=np.max(np.abs((L[:,4]-floor)*(4*A*B-(4-np.pi)*r*r)-displaced-L[:,1]))
    assert mismatch<.01
    if case=='roller':
        assert x[0].max()< -2.35 and x[-1].min()>2.35
        assert np.diff(L[:,1]).min()>-1e-9
        assert np.diff(L[:,2]).max()<1.e-9
        assert abs(L[-1,1]-L[0,1]-hits[:,3].sum())<1.e-9
        gap=np.minimum(np.hypot(x,bottom-4.36),np.hypot(x,10.14-top))-2.35
        assert gap.min() > -1.e-5
        assert np.hypot(jets[:,2],jets[:,4]-4.36).min()>2.35
        contact={'minimum_column_to_roller_clearance_cm':gap.min(),
                 'net_collection_ml':L[-1,1]-L[0,1]}
    else:
        assert L[0,2]==0 and bottom[0].min()>L[0,4]
        assert L[80,2]<L[60,2] and L[134,2]>L[80,2]+100
        assert L[-1,2]<L[134,2]-35 and jets[:,0].min()>134
        # In the partially immersed transition step the pad still
        # exchanges liquid directly with the bath. Audit after lift-off.
        lift=np.flatnonzero(bottom.min(axis=(1,2))<L[:,4])[-1]+1
        returns=hits[hits[:,0]>L[lift,0]+1.e-8,3].sum()
        assert abs(L[-1,1]-L[lift,1]-returns)<1.e-9
        contact={'minimum_column_to_floor_clearance_cm':(bottom-floor).min(),
                 'peak_pad_ml':L[134,2],'drips_returned_ml':hits[:,3].sum()}
    report={'case':case,'frames':len(L),'maximum_error_ml':residual,
            'max_waterline_reconstruction_difference_ml':mismatch,
            'impact_count':len(hits),'minimum_impact_margin_cm':clearance,
            'minimum_freeboard_cm':freeboard,'min_thickness_cm':h.min(),
            'final_min_thickness_cm':h[-1].min(),'trajectory_sha256':digest(p),**contact}
    print(json.dumps(report,indent=2))
    (root/'audit.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__ == "__main__":
    check(Path(sys.argv[1]))

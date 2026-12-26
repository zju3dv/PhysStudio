"""Check default production presets against their traces and optional state files."""
from pathlib import Path
import sys
import json
import numpy as np

def audit(directory):
    root=Path(directory)
    m=json.loads((root/'metrics.json').read_text())
    scene=m['scene']
    trace=m['trace']
    assert len(trace)==144 and m['fps']==24
    def column(name):
        return np.array([r[name] for r in trace],float)
    time=column('physics_time')
    assert (np.diff(time)>0.).all()
    assert np.array_equal(column('frame'),np.arange(144))
    pv=column('gas_pv')
    vol=column('volume')
    error=column('volume_error')
    gauge=column('gauge')
    contact=column('gap')
    peak=column('peak')
    assert np.nanmax(error)<1.e-4
    assert np.all(np.isfinite(gauge))
    assert (pv>=0.).all()
    report={'scene':scene,'minimum_gap':contact.min(),'max_volume_error':np.nanmax(error)}
    event=m['rupture']
    if scene=='balloon':
        assert 60<=event<=131
        assert contact[event]<.004 and contact.min()>-.0001
        assert column('tip_stretch')[event]>m['threshold']
        assert vol[event]>vol[0]*4.
        assert np.all(np.isnan(vol[event+1:])) and np.all(pv[event+1:]==0.)
        assert np.all(gauge[event+1:]==0.)
        assert peak[-1]<.6*peak[event]
        assert np.all(np.diff(column('detached_edges'))>=0)
        assert column('detached_edges')[-1]>100
        report.update(event=event,stretch=column('tip_stretch')[event],
                      volume_ratio=vol[event]/vol[0],final_peak=peak[-1])
    else:
        assert np.all(vol>m['dead_volume']) and np.isfinite(vol).all()
    if scene=='pack':
        assert np.max(np.diff(pv))<.01
        assert vol[-1]<vol[0]*.35
        assert m['seal']>0
        trapped=column('trapped_pv')
        assert trapped[-1]>0 and np.ptp(trapped[m['seal']:])<.001
        assert column('eye_boost')[-1]>10.
        assert contact.min()>-.002
        assert column('floor_fraction')[-1]>.32
        report.update(volume_ratio=vol[-1]/vol[0],trapped_pv=trapped[-1],
                      final_gauge=gauge[-1],eye_gauge=(column('eye_boost')+gauge)[-1])
    elif scene=='cushion':
        z=column('weight_z')
        i=int(np.argmin(z))
        assert np.ptp(pv)<1.e-3
        assert np.min(contact)>-.0049
        assert abs(contact[i])<.005 and .52<z[i]<.8
        assert gauge.max()>gauge[-1]*1.6
        assert z[i+2:i+22].max()>1.02
        assert vol[-1]>.97*vol[0]
        report.update(first_impact=i,min_weight_z=z[i],max_gauge=gauge.max(),
                      volume_recovery=vol[-1]/vol[0])
    # Read-only verification of stored geometry, independent of the Warp reductions.
    if (root/'states.npz').exists():
        state=np.load(root/'states.npz',allow_pickle=False)
        X=state['x']
        F=state['t']
        assert X.shape==(144,m['vertices'],3) and F.shape==(m['faces'],3)
        assert np.isfinite(X).all() and X[:,:,2].min()>=-1.e-6
        assert np.all(np.ptp(X[:,state['fixed']],axis=0)<1.e-6)
        assert np.allclose(X[:,:,2].max(axis=1),peak)
        assert np.allclose(state['time'],time)
        for i in range(144):
            p=X[i].astype('d')
            if np.isfinite(vol[i]):
                a,b,c=p[F].transpose(1,0,2)
                v=np.sum(np.cross(a,b)*c)/6.
                assert abs(v-vol[i])<1.e-4
            if scene!='pack':
                center=[.965,0.,1.39] if scene=='balloon' else [0.,0.,z[i]]
                radius=.097 if scene=='balloon' else .5
                assert np.linalg.norm(p-center,axis=-1).min()>radius-1.e-5
        report.update(geometry_checked=True)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    for directory in sys.argv[1:]:
        audit(directory)

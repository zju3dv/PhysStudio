"""Read-only validation of either the needle scene or its NO_PIN=1 control."""
import json, sys
from pathlib import Path
import numpy as np

def audit(folder):
    root=Path(folder)
    m=json.loads((root/'metrics.json').read_text())
    assert m['scene']=='balloon'
    rows=m['trace']
    assert len(rows)==144 and m['fps']==24
    def col(name):
        return np.array([row[name] for row in rows],float)
    time=col('physics_time')
    vol=col('volume')
    pressure=col('gauge')
    gas=col('gas_pv')
    stretch=col('tip_stretch')
    dent=col('indent')
    load=col('reaction')
    cut=col('detached_edges')
    event=int(m['rupture'])
    touch=int(m['first_contact'])
    assert np.all(np.diff(time)>0)
    assert np.array_equal(col('frame'),np.arange(144))
    assert np.nanmax(col('volume_error'))<1.e-4
    assert np.all(np.isfinite(pressure))
    assert np.all(gas>=0)
    assert vol[59]>vol[0]*6.
    assert np.ptp(vol[64:80])<.04*vol[59]
    report=dict(folder=str(root),contact=touch,rupture=event,volume_ratio=vol[59]/vol[0],
                volume_error=np.nanmax(col('volume_error')))
    if m['needle']:
        assert 59<touch<=event<124
        trigger=(load>.05)&(stretch>=m['threshold'])&(dent>.054)
        assert np.flatnonzero(trigger)[0]==event
        assert np.ptp(gas[59:event+1])<.01
        assert np.all(np.isnan(vol[event+1:]))
        assert np.all(gas[event+1:]==0.)
        assert np.all(np.diff(cut)>=0) and cut[event]==0 and cut[-1]>120
        assert pressure[-1]<.1
        assert col('peak')[-1]<.65*col('peak')[event]
        report.update(stretch=stretch[event],reaction=load[event],indent=dent[event],
                      end_height=col('peak')[-1],cut_edges=cut[-1])
    else:
        assert event==touch==-1
        assert not np.any(load) and not np.any(cut)
        assert np.ptp(gas[59:])<.01
        assert np.all(np.isfinite(vol)) and vol[-1]>.97*vol[59]
        report.update(end_height=col('peak')[-1])
    if (root/'states.npz').exists():
        state=np.load(root/'states.npz',allow_pickle=False)
        X,F=state['x'],state['t']
        assert X.shape==(144,m['vertices'],3) and F.shape==(m['faces'],3)
        assert np.isfinite(X).all() and X[:,:,2].min()>=-1.e-6
        assert np.all(np.ptp(X[:,state['fixed']],axis=0)<1.e-6)
        assert np.allclose(X[:,:,2].max(axis=1),col('peak'))
        assert np.allclose(state['time'],time)
        for i in np.flatnonzero(np.isfinite(vol)):
            p=X[i].astype('d')
            a,b,c=p[F].transpose(1,0,2)
            v=np.sum(np.cross(a,b)*c)/6.
            assert abs(v-vol[i])<1.e-4
        if event>=0:
            site=int(state['site'])
            target=state['tip'][event]
            gap=np.linalg.norm(X[event,site]-target)
            assert gap<.06
            opening=F[np.argmin(state['cut'])]
            assert np.linalg.norm(X[event,opening]-target,axis=1).min()<.09
            report['site_tip_separation']=gap
        report.update(geometry_checked=True)
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    for folder in sys.argv[1:]:audit(folder)

"""Sanity checks using full saved trajectories and fixed initial states."""
import numpy as np, json, sys
from pathlib import Path
base=Path(sys.argv[1])
result={}
for name in ['baseline',sys.argv[2]]:
    state=np.load(base/(name+'.npz'))
    x=state['x']
    assert x.shape==(168,19500,3) and np.isfinite(x).all()
    if name=='baseline':
        reference=x
    assert np.max(np.abs(x[0]-reference[0]))<.01
    displacement=np.linalg.norm(x-reference,axis=2)
    stats=dict(moved_over_1mm=int((displacement[-1]>1.).sum()),near_keytops=int(((abs(x[-1,:,2])<1)&(x[-1,:,0]<71)).sum()),outside=int(((x[-1,:,0]>76)|(abs(x[-1,:,1])>63)).sum()),above_keys_peak=int((x[:,:,2]>2).sum(1).max()))
    if name=='brush':
        fibers=state['geom'].reshape(168,1152,13,3)
        d=np.diff(fibers,axis=2)
        u=d/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-9)
        stats['bend_deg_percentiles']=np.percentile(np.arccos(np.clip(np.sum(u[:,:,1:,:]*u[:,:,:-1,:],axis=3),-1.,1.))*180/np.pi,[10,50,95,99,100]).tolist()
        stats['max_lag_mm']=float(np.max(fibers[:,:,0,0]-fibers[:,:,-1,0]))
    if name=='blower':
        stats['squeeze_mL']=float(np.sum(state['pose'][:,4])*(np.pi*2.5**2)/.62/24/4/1000)
    result[name]=stats
    if name!='baseline':
        assert stats['near_keytops']<.25*result['baseline']['near_keytops']
print(json.dumps(result,indent=2))
(base/'validation.json').write_text(json.dumps(result,indent=2))

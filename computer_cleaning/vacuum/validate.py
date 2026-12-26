"""Independent aperture, trajectory and curve checks. Requires NumPy only."""
import json
import sys
from pathlib import Path
import numpy as np
from layout import (FRAMES, FPS, SUB, AXIS, TANGENT, HALF_X, HALF_Q, CORNER,
                    seed, pose)

def validate(out):
    m=json.loads((out/'metrics.json').read_text())
    traces=json.loads((out/'traces.json').read_text(encoding='utf-8'))
    p,props,part,lint=seed()
    with np.load(out/'states.npz') as s:
        x,state,entry,motion=(s[k] for k in ['x','status','entry','substep_motion'])
        assert np.allclose(s['props'],props)
        assert np.array_equal(s['part'],part) and np.array_equal(s['lint'],lint)
        assert np.array_equal(s['motion'],motion[::SUB])
    n=len(p)
    assert x.shape==(FRAMES,n,3) and state.shape==(FRAMES,n)
    assert m['frames']==FRAMES and m['fps']==FPS and m['particles']==n
    assert np.allclose(x[0],p) and (state[0]==0).all()
    assert np.isfinite(x).all() and np.isfinite(entry).all()
    assert np.allclose(motion,[pose(i/SUB) for i in range((FRAMES-1)*SUB+1)])
    assert m['baseline']=={'captured':0,'max_displacement_mm':0.}
    captured=state>0
    assert np.all(state>=-1)
    ticks=state[-1]
    assert np.all(ticks<=(FRAMES-1)*SUB)
    assert np.array_equal(captured,(ticks>0)&(np.arange(FRAMES)[:,None]*SUB>=ticks))
    assert np.all(np.where(captured,state==ticks,True))
    assert np.allclose(x[captured],np.broadcast_to(x[-1],x.shape)[captured])
    ok=ticks>0
    tick=ticks[ok]
    assert (motion[tick,3]>0).all()
    hit_x,q,speed=entry[ok].astype(float).T
    assert (speed>0).all()
    a=np.abs(hit_x)-HALF_X+CORNER
    b=np.abs(q)-HALF_Q+CORNER
    sd=np.hypot(np.maximum(a,0.),np.maximum(b,0.))+np.minimum(np.maximum(a,b),0.)-CORNER
    margin=-sd-props[ok,0]
    assert np.min(margin)>-1.e-5
    # Impact must lie on the segment swept by this local aperture point.
    local=hit_x[:,None]*[1.,0.,0.]+q[:,None]*TANGENT
    delta=motion[tick,:3]-motion[tick-1,:3]
    err=x[-1,ok]-motion[tick-1,:3]-local
    frac=np.clip((err*delta).sum(1)/np.maximum((delta*delta).sum(1),1.e-15),0.,1.)
    miss=np.linalg.norm(err-frac[:,None]*delta,axis=1)
    assert miss.max()<1.e-4
    airborne=(state<0)&(x[:,:,2]>1.)
    curves=[captured.sum(1),airborne.sum(1),captured[:,part<3].sum(1),
            captured[:,part==3].sum(1),captured[:,lint].sum(1)]
    for k,counts in zip(['captured','airborne','fan','fins','lint'],curves):
        assert counts.tolist()==m[k]
    assert len(traces)==4
    for row,counts in zip(traces,curves):
        assert row['values']==counts.tolist() and row['digits']==0 and row['unit']=='particles'
    rates=[int(curves[i][-1])/m[region+'_initial'] for i,region in [(2,'fan'),(3,'fins')]]
    assert min(rates)>.8
    flights=airborne[:,ok].sum(0)
    report=dict(device=m['device'],verified_entries=int(ok.sum()),remaining=int(n-ok.sum()),
                fan_capture_fraction=rates[0],fins_capture_fraction=rates[1],
                peak_airborne=int(curves[1].max()),median_airborne_frames=float(np.median(flights)),
                min_aperture_margin_mm=float(margin.min()),max_impact_residual_mm=float(miss.max()),
                median_relative_entry_speed_mm_s=float(np.median(speed)),
                baseline=m['baseline'])
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    validate(Path(sys.argv[1]))

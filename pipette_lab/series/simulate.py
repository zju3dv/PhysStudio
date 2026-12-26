"""Warp integration and frame sampling for two slow-motion studies."""
import sys, os, json
from pathlib import Path
import numpy as np
import warp as wp
from series import *
from channels import cycle, FIELDS

def trace(label,unit,digits,values):
    return dict(label=label,unit=unit,digits=digits,values=np.round(np.asarray(values,dtype=float),digits+2).tolist())

def wells():
    c = np.array([rack(k/SUB) for k in range((FRAMES-1)*SUB+1)],'f')
    cmd = wp.array(c,dtype=float)
    s = wp.zeros((4,len(FIELDS)),dtype=float)
    d = wp.zeros((4,8,5),dtype=float)
    state, drops = [], []
    for f in range(FRAMES):
        if f:
            wp.launch(cycle,4,[cmd,s,d,1+(f-1)*SUB,SUB])
        state.append(s.numpy().copy())
        drops.append(d.numpy().copy())
    a,d = np.array(state),np.array(drops)
    residual = a[:,:,4]-a[:,:,0]-a[:,:,2]-a[:,:,5]-(d[:,:,:,0]*(d[:,:,:,4]<0)).sum(2)
    m = dict(fields=FIELDS,drawn_uL=a[-1,:,4].tolist(),received_uL=a[-1,:,5].tolist(),
             impacts=a[-1,:,7].tolist(),peak_wave_mm=float(abs(a[:,:,9]+a[:,:,11]).max()),
             volume_error_uL=float(abs(residual).max()),
             releases=[[int(np.ceil(t*HZ)) for t in lane[:,3] if t>0] for lane in d[-1]],
             landings=[[int(np.ceil(t*HZ)) for t in lane[:,4] if t>0] for lane in d[-1]])
    tr = [trace('Total liquid in tips','uL',1,a[:,:,0].sum(1)),trace('Total dispensed','uL',1,a[:,:,5].sum(1)),
          trace('Well 4 center depth','mm',2,INITIAL+a[:,3,5]/WA+a[:,3,9]+a[:,3,11]),
          trace('Drop impacts','drops',0,a[:,:,7].sum(1))]
    return dict(state=a,drops=d,pose=c[::SUB]),m,tr

def main(case,out):
    out.mkdir(parents=True,exist_ok=True)
    if os.getenv('WARP_CACHE_PATH'):
        wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
    wp.init()
    dev = os.getenv('PIPETTE_DEVICE','cuda:0').lower()
    with wp.ScopedDevice(dev):
        if case=='wells':
            data,m,tr = wells()
        elif case=='bridge':
            from capillary import bridge
            data,m,tr = bridge(trace)
        else:
            raise ValueError(case)
    assert all(np.isfinite(v).all() for v in data.values())
    m.update(case=case,frames=FRAMES,fps=FPS,simulation_hz=HZ,warp=wp.__version__,device=dev,substeps=SUB)
    np.savez(out/'states.npz',**data)
    for name,obj in [('metrics',m),('traces',tr)]:
        (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(m,indent=2),flush=True)
    assert m['volume_error_uL'] < 0.005

if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))

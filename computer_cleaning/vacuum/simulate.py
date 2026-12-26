"""Warp particle transport at a moving rectangular suction inlet."""
import os, sys, json
from pathlib import Path
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import (FRAMES, FPS, SUB, SLOW, SEED, HALF_X, HALF_Q, CORNER,
                    pose, surface, seed)

V = wp.vec3
DT = 1./(FPS*SUB*SLOW)
HX, HQ, RC = wp.constant(HALF_X), wp.constant(HALF_Q), wp.constant(CORNER)
wp.set_module_options({"enable_backward":False})

@wp.func
def slot(x:float, q:float):
    a = wp.abs(x)-HX+RC
    b = wp.abs(q)-HQ+RC
    return wp.sqrt(wp.max(a,0.)**2.+wp.max(b,0.)**2.)+wp.min(wp.max(a,b),0.)-RC

@wp.func
def floor_z(p:V, grid:wp.array2d(dtype=float)):
    i = int(wp.round((p[0]+48.)*16.))
    j = int(wp.round((p[1]+36.)*16.))
    if i>=0 and i<1441 and j>=0 and j<1153:
        return grid[i,j]
    return -8.

@wp.func
def wind(r:V, speed:float, t:float, phase:float):
    # Regularized finite slot sink with a turn under the trailing lip.
    d = .8*r[1]+.6*r[2]
    q = .6*r[1]-.8*r[2]
    edge = wp.max(0.,wp.abs(r[0])-6.6)
    rho2 = d*d + .98*q*q + 1.55*edge*edge
    turn = wp.clamp((q-1.55)*.29,0.,1.)
    turn = turn*turn*(3.-2.*turn)
    axial = (.85-5.4*turn)-d
    transverse = .48*wp.clamp(q,-1.7,1.7)-q
    side = wp.clamp(.77*r[0],-6.3,6.3)-r[0]
    direct = V(side,.8*axial+.6*transverse,.6*axial-.8*transverse)
    # Small unsteady crossflow, attenuated in the throat.
    eddy = V(wp.sin(181.*t+.54*q+phase),wp.sin(116.*t+.71*r[0]),
             wp.cos(.55*r[1]+phase-169.*t))
    decay = 65./(65.+rho2)
    return speed*decay*(wp.normalize(direct)+.145*(1.-decay)*eddy)

@wp.kernel
def integrate(x:wp.array(dtype=V), v:wp.array(dtype=V), props:wp.array(dtype=V),
              status:wp.array(dtype=int), entry:wp.array(dtype=V),
              grid:wp.array2d(dtype=float), old:V, mouth:V, speed:float,
              step:float, t:float, tick:int):
    i = wp.tid()
    if status[i]>0 or speed==0. and status[i]==0:
        return
    p = x[i]
    u = v[i]
    prop = props[i]
    r = p-mouth
    if status[i]==0 and wp.dot(r,r)>1550.:
        return
    air = wind(r,speed,t,wp.mod(float(i)*.573,6.283))
    beta = prop[1]
    if status[i]==0:
        if air[2]*beta<=9810.+prop[2]:
            return
        status[i] = -1
    target = air-V(0.,0.,9810./beta)
    u = target+(u-target)*wp.exp(-beta*step)
    b = p+step*u
    a0 = V(0.,.8,.6)
    a1 = V(0.,.6,-.8)
    d0 = wp.dot(p-old,a0)
    d1 = wp.dot(b-mouth,a0)
    if d0<0. and d1>=0. and speed>0.:
        frac = -d0/(d1-d0)
        hit = p-old+frac*((b-mouth)-(p-old))
        hq = wp.dot(hit,a1)
        if slot(hit[0],hq)<=-prop[0]:
            status[i] = tick
            entry[i] = V(hit[0],hq,(d1-d0)/step)
            x[i] = p+frac*(b-p)
            v[i] = V(0.)
            return
        if slot(hit[0],hq)<1.2:
            b = b-(d1+.01)*a0
            u = u-wp.max(0.,wp.dot(u,a0))*a0
    # Prevent penetration of the lower external wall on the approach.
    if d1>=0. and wp.abs(b[0]-mouth[0])<HX+1. and wp.dot(b-mouth,a1)<HQ+.92+prop[0]:
        b = b+(HQ+.92+prop[0]-wp.dot(b-mouth,a1))*a1
        u = u-wp.min(wp.dot(u,a1),0.)*a1
    z = floor_z(b,grid)+prop[0]
    if b[2]<z:
        if z-p[2]>.18:
            b[0] = p[0]
            b[1] = p[1]
            u[0] = -.13*u[0]
            u[1] = -.13*u[1]
            z = floor_z(p,grid)+prop[0]
        b[2] = z
        u[2] = wp.max(0.,-.12*u[2]-5.)
        u = u-wp.min(wp.length(u),step*5400.)*wp.normalize(u)
        if wp.length(u)<1.:
            u = V(0.)
            status[i] = 0
    x[i] = b
    v[i] = u

def main():
    case, path = sys.argv[1:]
    assert case=='vacuum'
    out = Path(path)
    out.mkdir(exist_ok=True,parents=True)
    device = os.getenv('PHYSSTUDIO_DEVICE','cuda:0').lower()
    wp.init()
    wp.set_device(device)
    p, props, part, lint = seed()
    n = len(p)
    grid = wp.array(surface(np.arange(1441)[:,None]/16.-48.,np.arange(1153)[None,:]/16.-36.),dtype=float)
    props_w = wp.array(props,dtype=V)
    motion = np.array([pose(i/SUB) for i in range((FRAMES-1)*SUB+1)])
    for active in (False,True):
        x = wp.array(p.copy(),dtype=V)
        v = wp.zeros(n,dtype=V)
        status = wp.zeros(n,dtype=int)
        entry = wp.zeros(n,dtype=V)
        xs, states = [], []
        for i,m in enumerate(motion):
            if i:
                wp.launch(integrate,n,[x,v,props_w,status,entry,grid,V(*motion[i-1,:3]),V(*m[:3]),
                                       float(m[3])*active,DT,i*DT,i])
            if i%SUB==0:
                xs.append(x.numpy().copy())
                states.append(status.numpy().copy())
        X, S = np.array(xs), np.array(states)
        assert np.isfinite(X).all()
        if not active:
            baseline = dict(captured=int((S[-1]>0).sum()),max_displacement_mm=float(np.max(np.abs(X-p))))
            assert np.all(S==0) and baseline['max_displacement_mm']==0.
            print('Zero suction',baseline,flush=True)
    captured = S>0
    airborne = (S<0)&(X[:,:,2]>1.)
    assert np.all(np.diff(captured.sum(1))>=0)
    counts = dict(captured=captured.sum(1),airborne=airborne.sum(1),
                  fan=captured[:,part<3].sum(1),fins=captured[:,part==3].sum(1),
                  lint=captured[:,lint].sum(1))
    results = dict(case=case,warp=wp.__version__,device=device,frames=FRAMES,fps=FPS,slow_motion=SLOW,
                   substeps=SUB,dt_seconds=DT,seed=SEED,particles=n,fan_initial=int((part<3).sum()),
                   fins_initial=int((part==3).sum()),lint_initial=int(lint.sum()),baseline=baseline,
                   **{k:a.tolist() for k,a in counts.items()})
    np.savez(out/'states.npz',x=X,status=S,props=props,part=part,lint=lint,motion=motion[::SUB],
             entry=entry.numpy(),substep_motion=motion)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    traces = [dict(label=label,unit='particles',digits=0,values=results[k])
              for k,label in [('captured','Captured'),('airborne','Airborne'),('fan','Fan captures'),('fins','Fin captures')]]
    (out/'traces.json').write_text(json.dumps(traces,ensure_ascii=False,indent=2),encoding='utf-8')
    for k,a in counts.items():
        print(k,a[::8],a[-1],'peak',max(a),flush=True)

if __name__=='__main__':
    main()

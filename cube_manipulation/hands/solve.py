"""Paired fixed-wrist Wave strokes. GPU layer dynamics and independent contact controls."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import warp as wp
from paths import frames, motion, specs
from puzzle import plan, split, turn, commit, HOME, IDENTITY, PITCH, FRAMES, FPS

SUB=96
DT=1./(FPS*SUB)
INERTIA=(.086/26.)*(12.*PITCH**2+9.*PITCH**2/6.)
KN=3300.
MU=.61
COG=.0159
DAMP=.00110

@wp.kernel
def bearing(steps:int,dt:float,inertia:float,nmoves:int,kn:float,mu:float,cog:float,damp:float,
            tactile:wp.array4d(dtype=float),trace:wp.array3d(dtype=float),forces:wp.array4d(dtype=float)):
    job=wp.tid()
    i=job%nmoves
    angle=float(0.)
    omega=float(0.)
    bristle=wp.vec2(0.,0.)
    trace[job,0,4]=tactile[i,0,0,0]
    trace[job,0,5]=tactile[i,0,0,2]
    for k in range(1,steps+1):
        normal=float(0.)
        moment=float(0.)
        for p in range(2):
            speed=(tactile[i,k,p,0]-tactile[i,k-1,p,0])/dt
            r=tactile[i,k,p,1]
            gap=tactile[i,k,p,2]
            load=wp.max(0.,-gap*kn)
            # Last two blocks remove one contact from the same mechanics.
            if job>=3*nmoves:
                if p==0:
                    load=0.
            elif job>=2*nmoves:
                if p==1:
                    load=0.
            slip=(speed-omega)*r
            u=bristle[p]+dt*slip
            cap=mu*load
            if job>=nmoves and job<2*nmoves:
                cap=0.
            trial=2300.*u+8.*slip
            force=wp.clamp(trial,-cap,cap)
            if wp.abs(trial)>cap or load==0.:
                u=force/2300.
            bristle[p]=u
            torque=force*r
            moment=moment+torque
            normal=normal+load
            forces[job,k,p,0]=torque
            forces[job,k,p,1]=load
        resist=cog*wp.sin(4.*angle)+damp*omega
        omega=omega+dt*(moment-resist)/inertia
        angle=angle+dt*omega
        trace[job,k,0]=angle
        trace[job,k,1]=omega
        trace[job,k,2]=moment
        trace[job,k,3]=normal
        trace[job,k,4]=tactile[i,k,0,0]
        trace[job,k,5]=tactile[i,k,0,2]

def run(scene,out):
    assert scene in ('solo','duo')
    wp.init()
    wp.set_device('cuda:0')
    moves,scramble,first,period,home,P,Q,g=plan(scene)
    m=len(moves)
    steps=period*SUB
    src=Path(__file__).resolve().parent
    with np.load(src/'calibration.npz') as cache:
        curves={k[len(scene):]:v for k,v in cache.items() if k.startswith(scene)}
    data=frames(scene,curves)
    hist=[int((home!=g).sum())]
    drives=np.stack([motion(scene,curves,move,steps) for move in moves])
    pressed=drives[:,:,:,2]<0
    pair=pressed.all(2)
    names=['thumb','index','middle','ring','little']
    digits=[[specs(scene,mv[0],p)[:2] for p in range(2)] for mv in moves]
    stats=dict(scene=scene,frames=FRAMES,fps=FPS,seed=0,device='cuda:0',
               scramble=scramble,known_inverse=moves,fixed_core=True,
               inertia_kg_m2=INERTIA,dt_seconds=DT,friction=MU,pad_stiffness_N_m=KN,
               detent_Nm=COG,damping_Nms=DAMP,first=first,period=period,
               fingers=digits,digit_names=[[s+'_'+names[i] for s,i in move] for move in digits],
               max_pad_compression_mm=float(-drives[:,:,:,2].min()*1000),
               fixed_wrist=True,hinges_per_hand=22,joint_limits_checked=True,
               source=(src/'SHARPA_REVISION.txt').read_text().strip(),
               limitations='Known inverse. Kinematic joints and rigid posts. Fixture restrains the core and inactive layers. Two material contact patches, reduced torsional dynamics and a passive fourfold detent. Illustrative friction and bearing parameters.')
    for side in ('left','right'):
        if side in data:
            root=data[side][:,0]
            assert np.array_equal(root,np.repeat(root[:1],FRAMES,axis=0))
            stats[side+'_wrist_pose']=root[0].tolist()
    result=wp.zeros((4*m,steps+1,6),dtype=wp.float32,device='cuda:0')
    pads=wp.zeros((4*m,steps+1,2,2),dtype=wp.float32,device='cuda:0')
    args=[steps,DT,INERTIA,m,KN,MU,COG,DAMP,wp.array(drives,dtype=wp.float32,device='cuda:0'),result,pads]
    wp.launch(bearing,dim=4*m,inputs=args,device='cuda:0')
    y=result.numpy()
    force=pads.numpy()
    assert np.isfinite(y).all() and np.isfinite(force).all()
    ctrl=np.max(np.abs(y[m:2*m,:,0]))
    z=y[:m]
    d=np.array([split(move)[1] for move in moves])
    err=z[:,-1,0]-d*np.pi/2
    release=[np.flatnonzero(mask)[-1] for mask in pressed.any(2)]
    tau=force[:m,:,:,0]
    N=force[:m,:,:,1]
    power=tau*z[:,:,1,None]
    work=1000*np.trapz(power,dx=DT,axis=1)
    positive=1000*np.trapz(np.maximum(power,0),dx=DT,axis=1)
    frac=positive/positive.sum(1,keepdims=True)
    print('terminal errors rad',err,'rates',z[:,-1,1],'angles at release',z[np.arange(m),release,0],flush=True)
    print('work mJ',work,'positive shares',frac,'single-pad maximum deg',np.rad2deg(abs(y[2*m:,:,0]).max(1)),flush=True)
    assert ctrl==0. and np.max(abs(err))<.005 and np.max(abs(z[:,-1,1]))<.15
    assert np.all(tau[~pressed]==0) and np.allclose(tau.sum(2),z[:,:,2])
    assert np.all(abs(tau)<=MU*N*drives[:,:,:,1]+1e-7)
    assert np.min(frac)>.15 and np.all(work>0)
    stats.update(frictionless_max_rad=float(ctrl),terminal_error_rad=err.tolist(),
                 terminal_rates_rad_s=z[:,-1,1].tolist(),
                 peak_normal_N=float(z[:,:,3].max()),peak_torque_Nm=float(abs(z[:,:,2]).max()),
                 release_angles_deg=np.rad2deg(z[np.arange(m),release,0]).tolist(),
                 pair_contact_seconds=(DT*pair.sum(1)).tolist(),
                 pair_positive_power_seconds=(DT*(power>0).all(2).sum(1)).tolist(),
                 per_digit_peak_normal_N=N.max(1).tolist(),
                 per_digit_peak_torque_Nm=np.abs(tau).max(1).tolist(),
                 per_digit_net_work_mJ=work.tolist(),per_digit_positive_work_share=frac.tolist(),
                 lead_only_max_deg=np.rad2deg(abs(y[2*m:3*m,:,0]).max(1)).tolist(),
                 helper_only_max_deg=np.rad2deg(abs(y[3*m:,:,0]).max(1)).tolist(),
                 lead_only_final_deg=np.rad2deg(y[2*m:3*m,-1,0]).tolist(),
                 helper_only_final_deg=np.rad2deg(y[3*m:,-1,0]).tolist(),
                 contact_drive_mismatch_deg=float(np.rad2deg(abs(drives[:,:,0,0]-drives[:,:,1,0])[pair].max())))
    positions=[];orient=[]
    j=0
    for frame in range(FRAMES):
        while j<m and frame>=first+(j+1)*period:
            P,Q,g=commit(P,Q,g,moves[j])
            hist.append(int((g!=home).sum()))
            j+=1
        t=frame-first-j*period
        if j<m and t>=0:
            p,q=turn(P,Q,moves[j],z[j,t*SUB,0])
        else:
            p,q=P,Q
        positions.append(p*PITCH)
        orient.append(q)
    assert hist[-1]==0 and np.array_equal(P,HOME) and np.array_equal(Q,IDENTITY)
    stats.update(facelets_misplaced=hist,solved=True,independent_facelet_check=True)
    stats['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in list(src.glob('*.py'))+[src/'calibration.npz']}
    np.savez_compressed(out/'state.npz',p=positions,Q=orient,trace=y,tactile=drives,forces=force,**data)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))

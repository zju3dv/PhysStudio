"""Reduced-coordinate cube mechanics. No prescribed face angles."""
import json, hashlib, sys
from pathlib import Path
import numpy as np
import warp as wp
from puzzle import (FPS,FRAMES,HOME,IDENTITY,HALF,PLANS,PITCH,NAMES,split,
                    plan,commit,turn)
from sharpa import Wave,right,left,control,audit,smooth,profile,DEPTH

SUB=96
DT=1./(FPS*SUB)
INERTIA=(.086/26.)*(12.*PITCH**2+9.*PITCH**2/6.)

@wp.kernel
def bearing(steps:int, dt:float, inertia:float,
            drives:wp.array2d(dtype=float), radius:wp.array(dtype=float),
            height:wp.array(dtype=float), npads:int, nmoves:int,
            trace:wp.array3d(dtype=float)):
    # Each job integrates one interlocked outer layer, plus a frictionless control.
    job=wp.tid()
    i=job%nmoves
    mu=float(.89)
    if job>=nmoves:
        mu=0.
    angle=float(0.)
    omega=float(0.)
    bristle=wp.vec4(0.,0.,0.,0.)
    for k in range(1,steps+1):
        a=drives[i,k]
        speed=(a-drives[i,k-1])/dt
        gap=drives[nmoves+i,k]
        load=float(0.)
        torque=float(0.)
        for p in range(4):
            if p<npads:
                r=radius[p]
                f=wp.max(0.,4400.*(height[p]-gap))
                slip=(speed-omega)*r
                u=bristle[p]+dt*slip
                cap=f*mu
                trial=1850.*u+6.*slip
                force=wp.clamp(trial,-cap,cap)
                if wp.abs(trial)>cap:
                    u=force/1850.
                bristle[p]=u
                load=load+f
                torque=torque+r*force
        # Four-fold magnetic detent, viscous bearing and regularized drag.
        resist=.010*wp.sin(4.*angle)+.00051*omega+.0022*wp.tanh(omega/.80)
        omega=omega+dt*(torque-resist)/inertia
        angle=angle+dt*omega
        trace[job,k,0]=angle
        trace[job,k,1]=omega
        trace[job,k,2]=torque
        trace[job,k,3]=load
        trace[job,k,4]=a
        trace[job,k,5]=gap

def robot_cmd(u):
    return -.00048+.019*(smooth((u-.63)/.18)+1.-smooth((u+.17)/.17))

def run(scene,out):
    wp.init()
    wp.set_device('cuda:0')
    moves,scramble,first,period,home,P,Q,g=plan(scene)
    m=len(moves)
    steps=period*SUB
    drive=np.zeros((2*m,steps+1),np.float32)
    hist=[int((home!=g).sum())]
    stats=dict(scene=scene,frames=FRAMES,fps=FPS,seed=0,device='cuda:0',
               scramble=scramble,known_inverse=moves,fixed_core=True,
               inertia_kg_m2=INERTIA,dt_seconds=DT,friction=.89,
               limitations='Known inverse, kinematic manipulators. Ideal constraints hold inactive layers. One dynamic coordinate per move. No full-body dynamics or autonomous planning.')
    data={}
    if scene!='robot':
        hand=Wave('right')
        pads,clearance=audit(hand)
        stats.update(active_pads_m=pads.tolist(),minimum_rigid_clearance_at_press_mm=clearance*1e3,
                     source=(Path(__file__).parent/'SHARPA_REVISION.txt').read_text().strip())
        rad=np.linalg.norm(pads[:,1:],axis=1)
        height=pads[:,0]
        if scene=='duo':
            other=Wave('left')
            q,M=left(other)
            data['left_q'],data['left']=q,M
            support=[]
            for i,V in other.pads[:4]:
                v=V@M[i,:3,:3].T+M[i,:3,3]
                support.append(float((HALF-np.min(abs(v).max(axis=1)))*1000))
            assert min(support)>0 and max(support)<.5
            stats.update(left_support_compression_mm=support)
    else:
        rad=np.full(4,PITCH)
        height=np.zeros(4)
    for j,move in enumerate(moves):
        for k in range(steps+1):
            t=k/SUB
            drive[j,k]=split(move)[1]*np.pi/2*profile(t,period)
            drive[m+j,k]=robot_cmd(t/period) if scene=='robot' else control(moves,j,t,period)[2]
    result=wp.zeros((2*m,steps+1,6),dtype=wp.float32,device='cuda:0')
    args=[steps,DT,INERTIA]+[wp.array(v,dtype=wp.float32,device='cuda:0') for v in [drive,rad,height]]+[len(rad),m,result]
    wp.launch(bearing,dim=2*m,inputs=args,device='cuda:0')
    y=result.numpy()
    assert np.isfinite(y).all()
    ctrl=np.max(np.abs(y[m:,:,0]))
    z=y[:m]
    end=z[:,-1,0]
    d=np.array([split(move)[1] for move in moves])
    err=end-d*np.pi/2
    print('errors rad',err,'rates',z[:,-1,1],flush=True)
    assert ctrl==0. and np.max(abs(err))<.005 and np.max(abs(z[:,-1,1]))<.15
    stats.update(frictionless_max_rad=float(ctrl),terminal_error_rad=err.tolist(),
                 terminal_rates_rad_s=z[:,-1,1].tolist(),
                 peak_normal_N=float(z[:,:,3].max()),peak_torque_Nm=float(abs(z[:,:,2]).max()),
                 peak_lag_deg=float(np.rad2deg(abs(z[:,:,4]-z[:,:,0]).max())))
    positions=[];orient=[];robot=[];right_q=[];matrices=[]
    j=0
    for frame in range(FRAMES):
        while j<m and frame>=first+(j+1)*period:
            P,Q,g=commit(P,Q,g,moves[j])
            hist.append(int((g!=home).sum()))
            j+=1
        t=frame-first-min(j,m-1)*period
        if j<m and t>=0:
            p,q=turn(P,Q,moves[j],z[j,t*SUB,0])
        else:
            p,q=P,Q
        positions.append(p*PITCH)
        orient.append(q)
        if scene!='robot':
            cmd=control(moves,min(j,m-1),t,period)
            angles,mat=right(hand,cmd)
            right_q.append(angles)
            matrices.append(mat)
        else:
            actuators=np.zeros((6,2))
            actuators[:,1]=.01852
            for i,move in enumerate(moves):
                u=(frame-first)/period-i
                f=NAMES.index(move[0])
                actuators[f,0]+=split(move)[1]*np.pi/2*profile(u,1.)
                if -.17<=u<=1.:
                    actuators[[f,f^1],1]=robot_cmd(u)
            robot.append(actuators)
    assert hist[-1]==0 and np.array_equal(P,HOME) and np.array_equal(Q,IDENTITY)
    stats.update(facelets_misplaced=hist,solved=True,independent_facelet_check=True)
    if scene!='robot':
        data.update(right_q=right_q,right=matrices)
        stats.update(joint_limits_checked=True,hinges_per_hand=22)
    else: data.update(robot=robot)
    stats['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    np.savez_compressed(out/'state.npz',p=positions,Q=orient,trace=y,**data)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))

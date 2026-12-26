"""Simultaneous tangential strokes on a common face, using fixed MJCF wrist poses."""
from fit import model,mount,duo,arc,REST,SL,finger,fk_finger
from puzzle import split,PLANS,FRAMES,HALF
import numpy as np
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear

HERE=Path(__file__).resolve().parent
DINACTIVE=np.array([.53,.12,.32,-.04,.42, .075,.04,.51,.24,
                 -.058,0,.49,.28, -.074,.175,.47,.36, .018,-.118,.205,.54,.34])

def specs(scene,face,helper=0):
    if scene=='solo':
        base=mount(.051,.163,.051,-.12)
        if helper:
            if face=='U': return 'right',3,base,np.pi-1.790,np.pi-.55
            return 'right',2,base,np.pi+.53,np.pi+1.505
        if face=='U': return 'right',4,base,-.64,.61
        return 'right',1,base,-.398,.52
    base=duo(face,.095,.162,.012)
    if helper:
        if face=='U': return 'left',2,base,np.pi-1.15,np.pi+.10
        return 'right',2,base,np.pi-.10,np.pi+1.15
    if face=='U': return 'left',1,base,-.245,.915
    return 'right',1,base,-.915,.245

def smooth(u):
    x=np.clip(u,0.,1.)
    return (x*x*x*(10+x*(-15+6*x)))

def tactile(scene,face,helper,q):
    """Angular drive from material-point velocity on the STL contact patch."""
    side,i,M,_,_=specs(scene,face,helper)
    V,W,joints,bounds=finger(side,i)
    n=split(face)[0]
    assert np.min(q-bounds[0])>=-1e-10 and np.min(bounds[1]-q)>=-1e-10
    pose=np.broadcast_to(M,(len(q),4,4)).copy()
    for j,(_,m,axis,_,_) in enumerate(joints):
        pose=pose@m
        pose[:,:3,:3]=pose[:,:3,:3]@Rotation.from_rotvec(q[:,j,None]*axis).as_matrix()
    a=pose[:,:3,:3];b=pose[:,:3,3]
    axis=n@a
    h=axis@V.T
    z=h.min(1)
    c=np.exp((z[:,None]-h)*7800)
    cp=c@V/c.sum(1)[:,None]
    point=np.einsum('fij,fj->fi',a,cp)+b
    gap=z+b@n-HALF
    shell=(axis@W.T).min(1)+b@n-HALF
    r=np.linalg.norm(np.cross(n,point),axis=1)
    v=np.einsum('fij,fj->fi',np.diff(a,axis=0),.5*(cp[1:]+cp[:-1]))+np.diff(b,axis=0)
    tangent=np.cross(n,.5*(point[1:]+point[:-1]))
    dphi=(tangent*v).sum(1)/(tangent**2).sum(1)
    phi=np.r_[0.,np.cumsum(dphi)]
    return phi,gap,r,shell,cp

def prelift(scene,face,helper,q,cp):
    # Solve local material Jacobian for normal preload with minimal tangential drag.
    side,i,M,_,_=specs(scene,face,helper)
    V,W,joints,bounds=finger(side,i)
    n=split(face)[0]
    def world(q):
        A=fk_finger(M,q,joints)
        return A[:3,:3]@cp+A[:3,3]
    J=np.column_stack([(world(q+u*1e-6)-world(q))/1e-6 for u in np.eye(len(q))])
    result=lsq_linear(np.vstack([J,np.eye(len(q))*.002]),np.r_[.00165*n,np.zeros(len(q))],bounds=bounds-q)
    return q+result.x

def controller(scene):
    curves={}
    for face in 'UR':
        pair=[]
        for p in [0,1]:
            side,i,M,lo,hi=specs(scene,face,p)
            radius=(.015 if p else .0205) if scene=='solo' and face=='R' else (.014 if p else .0175)
            q=arc(i,M,face,lo,hi,radius,side,count=33)
            phi,g,r,s,cp=tactile(scene,face,p,q)
            assert np.all(np.diff(phi)>0)
            pair.append((q,phi))
        # Parameterize by material angle instead of following the geometric extremum.
        limit=min(a[-1] for q,a in pair)
        for p,(q,phi) in enumerate(pair):
            t=np.linspace(0.,limit,41)+(phi[-1]-limit)*.5
            nodes=PchipInterpolator(phi,q)(t)
            _,_,_,_,cp=tactile(scene,face,p,nodes)
            lift=[prelift(scene,face,p,nodes[j],cp[j]) for j in [0,-1]]
            curves[face+str(p)]=np.vstack([lift[0],nodes,lift[1]])
    return curves

def digit(scene,curves,move,phase,p):
    face=move[0]
    side,i,M,lo,hi=specs(scene,face,p)
    path=curves[face+str(p)][::split(move)[1]]
    u=smooth((phase-.255)/.405)
    q=PchipInterpolator(np.linspace(0,1,len(path)-2),path[1:-1])(u)
    rest=(REST if scene=='solo' else DINACTIVE)[SL[i]]
    lift=np.where(phase[...,None]<.5,path[0],path[-1])
    grip=smooth((phase-.17)/.085)*(1.-smooth((phase-.66)/.085))
    active=smooth(phase/.17)*(1.-smooth((phase-.745)/.185))
    return rest+active[...,None]*(lift-rest+grip[...,None]*(q-lift))

def frames(scene,curves):
    moves,first,period=PLANS[scene]
    qdata={}
    for face in 'UR':
        for p in [0,1]:
            side,i,M,lo,hi=specs(scene,face,p)
            rest=REST if scene=='solo' else DINACTIVE
            if side+'_q' not in qdata: qdata[side+'_q']=np.tile(rest,(FRAMES,1))
            for j,move in enumerate(moves.split()):
                if move[0]!=face: continue
                u=(np.arange(FRAMES)-first-j*period)/period
                mask=(u>=0)&(u<1.)
                qdata[side+'_q'][mask,SL[i]]=digit(scene,curves,move,u[mask],p)
            qdata[side]=np.stack([model(side).fk(q,M) for q in qdata[side+'_q']])
    return qdata

def motion(scene,curves,move,steps):
    data=[]
    for p in [0,1]:
        q=digit(scene,curves,move,np.linspace(0.,1.,steps+1),p)
        phi,gap,r,shell,_=tactile(scene,move[0],p,q)
        mask=gap<0
        phi-=phi[mask][0]
        print(scene,move,p,'sweep',round(phi[mask][-1],4),'depth',round(-gap.min()*1000,4),'hard min',round(shell.min()*1000,4),'r mm',np.round(r[mask].min()*1000,3),np.round(r[mask].max()*1000,3))
        assert shell.min()>0 and gap.min()>-.00065 and np.abs(phi[mask][-1])>.95
        data.append(np.stack([phi,r,gap],axis=1))
    return np.stack(data,axis=1)

if __name__=='__main__':
    all_curves={}
    for scene in ['solo','duo']:
        curves=controller(scene)
        all_curves.update({scene+key:array for key,array in curves.items()})
        np.savez(HERE/(scene+'_poses.npz'),**frames(scene,curves))
    np.savez(HERE/'calibration.npz',**all_curves)

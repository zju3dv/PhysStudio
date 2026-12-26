"""Progressive A4 sheet debonding (mm, s)."""
import os
import warp as wp
import numpy as np
import json, argparse, hashlib
from pathlib import Path
from math import pi

wp.init()
wp.set_device(os.environ.get('PHYSSTUDIO_DEVICE','cuda:0'))
wp.config.enable_backward=False

@wp.kernel
def integrate(x:wp.array(dtype=wp.vec3), v:wp.array(dtype=wp.vec3), prev:wp.array(dtype=wp.vec3),
              w:wp.array(dtype=float), grip:wp.array(dtype=wp.vec3), h:float):
    i=wp.tid()
    prev[i]=x[i]
    if w[i]>0.:
        x[i]+=v[i]*h+wp.vec3(0.,0.,-9810.)*h*h
    else:
        x[i]=grip[i]

@wp.kernel
def finish(x:wp.array(dtype=wp.vec3), v:wp.array(dtype=wp.vec3), prev:wp.array(dtype=wp.vec3), h:float, damp:float):
    i=wp.tid()
    p=x[i]
    if p[2]<0.:
        p[2]=0.
        x[i]=p
    vel=(p-prev[i])/h
    if p[2]<0.03:
        xy=wp.vec3(vel[0],vel[1],0.)
        vel-=wp.normalize(xy)*wp.min(wp.length(xy),h*1600.)
    v[i]=vel*damp

@wp.kernel
def distance(x:wp.array(dtype=wp.vec3), w:wp.array(dtype=float), e:wp.array(dtype=wp.vec2i), rest:wp.array(dtype=float), coef:float):
    k=wp.tid()
    i=e[k][0]
    j=e[k][1]
    d=x[i]-x[j]
    f=(wp.length(d)-rest[k])*wp.normalize(d)*coef/wp.max(1.,w[i]+w[j])
    x[i]-=w[i]*f
    x[j]+=w[j]*f

@wp.kernel
def flex(x:wp.array(dtype=wp.vec3), w:wp.array(dtype=float), e:wp.array(dtype=wp.vec3i), coef:float):
    k=wp.tid()
    i=e[k][0]
    j=e[k][1]
    l=e[k][2]
    d=x[i]-2.*x[j]+x[l]
    d*=coef/wp.max(1.,w[i]+4.*w[j]+w[l])
    x[i]-=w[i]*d
    x[j]+=2.*w[j]*d
    x[l]-=w[l]*d

@wp.kernel
def join(x:wp.array(dtype=wp.vec3), n:int, m:int, released:wp.array(dtype=int), fatigue:wp.array(dtype=float),
         toughness:wp.array(dtype=float), scale:float, peak:wp.array(dtype=float)):
    j=wp.tid()
    i=j*n
    k=i+n*m
    if released[j]==0:
        gap=wp.length(x[i]-x[k])
        peak[j]=wp.max(peak[j],gap)
        if j==0 or released[wp.max(0,j-1)]==1:
            fatigue[j]+=scale*wp.max(0.,gap-0.025)
        p=(x[i]+x[k])*0.5
        x[i]=p
        x[k]=p
    else:
        # One-sided nonpenetration on the separated rims in the pulling direction.
        dx=wp.max(0.,0.28+x[i][0]-x[k][0])
        x[i]-=wp.vec3(0.5*dx,0.,0.)
        x[k]+=wp.vec3(0.5*dx,0.,0.)

@wp.kernel
def fracture(released:wp.array(dtype=int), fatigue:wp.array(dtype=float), toughness:wp.array(dtype=float)):
    i=wp.tid()
    if fatigue[i]>=toughness[i]:
        released[i]=1

def smooth(t):
    u=np.clip(t,0.,1.)
    return u*u*(3.-2.*u)

def tear(out, tissue, frames, fps, toughness):
    seed=416 if tissue else 418
    rng=np.random.default_rng(seed)
    width,length=(236.,236.) if tissue else (210.,297.)
    n,m=(20,39) if tissue else (16,45)
    X=np.linspace(0,width/2,n)
    Y=np.linspace(length/2,-length/2,m)
    x,y=np.meshgrid(X,Y)
    a=np.linspace(0.,1.,m)
    path=(5.2*np.sin(5.7*a)+2.*np.sin(19.*a)+rng.normal(0.,0.38,m))*(1.85 if tissue else 0.72)
    path=path[:,None]*(1.-2.*x/width)
    base=np.array([np.stack([s*x+path,y,np.zeros_like(x)],-1) for s in [-1.,1.]])
    slow=np.zeros((2,m,n),bool)
    slow[:,:2,2:7]=True
    free=(~slow).astype('f').ravel()
    def array(a,dt=wp.float32):return wp.array(np.ascontiguousarray(a),dtype=dt)
    P=base.reshape(-1,3).astype('f')
    pos=array(P,wp.vec3)
    prev=wp.zeros_like(pos)
    vel=wp.zeros_like(pos)
    wt=array(free)
    goal=array(P,wp.vec3)
    bonded=wp.zeros(m,dtype=wp.int32)
    damage=wp.zeros(m,dtype=wp.float32)
    peak=wp.zeros(m,dtype=wp.float32)
    cap=array(toughness*rng.uniform(0.6,1.45,m))
    ids=np.arange(2*m*n,dtype=np.int32).reshape(2,m,n)
    bars=[]; bends=[]
    for axis in [1,2]:
        q=ids.swapaxes(2,axis)
        for i in range(2):
            u=q[:,:,i:-1:2].ravel()
            v=q[:,:,i+1::2].ravel()
            bars.append((array(np.stack([u,v],1),wp.vec2i),array(np.linalg.norm(P[u]-P[v],axis=1)),1.))
        for i in range(3):
            u=q[:,:,i:-2:3].ravel()
            v=q[:,:,i+1:-1:3].ravel()
            r=q[:,:,i+2::3].ravel()
            bends.append(array(np.stack([u,v,r],1),wp.vec3i))
    for q in (ids,ids[:,:,::-1]):
        for i in range(2):
            u=q[:,i:-1:2,:-1].ravel()
            v=q[:,i+1::2,1:].ravel()
            bars.append((array(np.stack([u,v],1),wp.vec2i),array(np.linalg.norm(P[u]-P[v],axis=1)),0.85))
    sub=20;it=7
    h=1./(fps*sub)
    def step():
        wp.launch(integrate,len(P),inputs=[pos,vel,prev,wt,goal,h])
        for _ in range(it):
            for e in bends:wp.launch(flex,len(e),inputs=[pos,wt,e,0.065 if tissue else 0.69])
            for e,l,k in bars:wp.launch(distance,len(e),inputs=[pos,wt,e,l,k])
            wp.launch(join,m,inputs=[pos,n,m,bonded,damage,cap,h/it,peak])
        wp.launch(fracture,m,inputs=[bonded,damage,cap])
        wp.launch(finish,len(P),inputs=[pos,vel,prev,h,float(np.exp(-h*(13. if tissue else 9.)))])
    if wp.get_device().is_cuda:
        with wp.ScopedCapture() as capture:
            step()
        def advance():
            wp.capture_launch(capture.graph)
    else:
        advance = step
    states=[]; snapshots=[]; stats=[]
    for frame in range(frames):
        for tick in range(sub):
            t=(frame+tick/sub)/frames
            g=base.copy()
            for index,s in enumerate((-1.,1.)):
                lift=smooth(t/0.19)
                u=smooth((t-0.055)/0.89)
                pull=3.*smooth((t-0.04)/0.2)+40.*u+18.*smooth((t-.75)/.24)
                angle=np.deg2rad((13. if tissue else 9.)*lift*(1.-1.35*u))
                c=np.cos(angle);sn=np.sin(angle)
                d=x-X[4]
                roll=(0.38 if tissue else 0.25)*np.sin(9.*t+1.2*index)*lift
                pitch=(0.46+0.13*s)*lift
                dr=d*np.cos(roll)
                yr=(y-Y[0])*np.cos(pitch)-d*np.sin(roll)*np.sin(pitch)
                g[index,:,:,0]+=s*(pull+dr*c-d+yr*sn)
                g[index,:,:,1]+=-dr*sn+yr*c-(y-Y[0])+s*(11.*u)+9.*np.sin(7.*t)*lift
                g[index,:,:,2]=lift*(34.+8.*s+8.*np.sin(8.*t+index))+d*np.sin(roll)*np.cos(pitch)+(y-Y[0])*np.sin(pitch)
            goal.assign(g.reshape(-1,3).astype('f'))
            advance()
        current=pos.numpy().reshape(base.shape).copy()
        states.append(current)
        released=bonded.numpy().copy()
        snapshots.append(released)
        if frame%12==0 or frame==frames-1:
            print(frame,released.sum(),'z',current[...,2].max(),'peak',peak.numpy().max(),'damage',damage.numpy().max(),flush=True)
    np.savez(out/'states.npz',xyz=states,rest=base,opened=snapshots,damage=damage.numpy(),capacity=cap.numpy(),peak=peak.numpy(),fps=fps)
    return dict(seed=seed,substeps=sub,iterations=it,grid=[2,m,n],width=width,length=length,broken=list(map(int,np.sum(snapshots,1))),resistance=toughness)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--toughness',type=float,default=.048)
    p.add_argument('--frames',type=int,default=168)
    p.add_argument('--fps',type=int,default=24)
    a=p.parse_args()
    out=Path(a.run)
    out.mkdir(parents=True,exist_ok=False)
    rec=tear(out,False,a.frames,a.fps,a.toughness)
    rec.update({k:v for k,v in vars(a).items() if k != "run"})
    rec.update(warp=wp.__version__,device=wp.get_device().name,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'settings.json').write_text(json.dumps(rec,indent=2))


if __name__ == "__main__":
    main()

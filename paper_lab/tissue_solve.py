"""Warp sheet extraction from a rounded slot, followed by cohesive damage. mm, s."""
from pathlib import Path
import os
import warp as wp
import numpy as np
import argparse, json, hashlib
wp.init()
wp.set_device(os.environ.get('PHYSSTUDIO_DEVICE','cuda:0'))
wp.config.enable_backward=False

@wp.kernel
def predict(x:wp.array(dtype=wp.vec3), v:wp.array(dtype=wp.vec3), prev:wp.array(dtype=wp.vec3),
            w:wp.array(dtype=float), grip:wp.array(dtype=wp.vec3), h:float, clk:wp.array(dtype=float)):
    i=wp.tid()
    p=x[i]
    prev[i]=p
    if w[i]>0.:
        t=clk[0]
        # Light, nonuniform cross-draft and a velocity-dependent air resistance.
        air=wp.vec3(28.*wp.sin(3.4*t+p[2]*0.024),42.*wp.sin(4.35*t+0.028*p[0]+p[2]*0.018)+16.*wp.cos(8.51*t-p[2]*0.042),0.)*wp.smoothstep(88.,140.,p[2])
        u=v[i]-air
        acc=wp.vec3(0.,0.,-9810.)-u*(6.+0.014*wp.length(u))
        x[i]+=v[i]*h+acc*h*h
    else:
        x[i]=grip[i]

@wp.kernel
def contact(x:wp.array(dtype=wp.vec3), prev:wp.array(dtype=wp.vec3), impulses:wp.array(dtype=float)):
    i=wp.tid()
    p=x[i]
    z=p[2]
    if z<85.0:
        p=wp.vec3(wp.clamp(p[0],-110.,110.),wp.clamp(p[1],-58.,58.),wp.max(6.,p[2]))
    # Signed distance to a thick die-cut lid with a capsule-shaped hole.
    if z>84. and z<94.:
        q=wp.vec3(p[0]-wp.clamp(p[0],-65.,65.),p[1],0.)
        a=13.-wp.length(q)
        b=wp.abs(z-88.)-1.
        h=wp.max(a,0.)
        k=wp.max(b,0.)
        d=wp.sqrt(h*h+k*k)+wp.min(wp.max(a,b),0.)-1.35
        if d<0.:
            n=-wp.normalize(q)
            v=wp.vec3(0.,0.,wp.sign(z-88.))
            if h+k>0.:
                n=wp.normalize(h*n+k*v)
            elif a<b:
                n=v
            p-=d*n
            delta=p-prev[i]
            tan=delta-wp.dot(delta,n)*n
            p-=wp.min(-0.245*d,wp.length(tan))*wp.normalize(tan)
            impulses[i]-=d
    x[i]=p

@wp.kernel
def finish(x:wp.array(dtype=wp.vec3),prev:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),h:float):
    i=wp.tid()
    v[i]=(x[i]-prev[i])/h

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
def flex(x:wp.array(dtype=wp.vec3), w:wp.array(dtype=float), e:wp.array(dtype=wp.vec3i), memory:wp.array(dtype=float), coef:float):
    k=wp.tid()
    i=e[k][0]
    j=e[k][1]
    l=e[k][2]
    d=x[i]-2.*x[j]+x[l]
    # Rest curvature from creases retained in the packed tissue.
    if memory[k]!=0.:
        lateral=x[l]-x[i]
        n=wp.normalize(wp.vec3(-lateral[1],lateral[0],0.))
        d-=n*memory[k]
    d*=coef/wp.max(1.,w[i]+4.*w[j]+w[l])
    x[i]-=w[i]*d
    x[j]+=2.*w[j]*d
    x[l]-=w[l]*d

@wp.kernel
def join(x:wp.array(dtype=wp.vec3), n:int, m:int, released:wp.array(dtype=int), fatigue:wp.array(dtype=float),
         scale:float, peak:wp.array(dtype=float), elastic:float):
    j=wp.tid()
    i=j*n
    k=i+n*m
    if released[j]==0:
        gap=x[k][0]-x[i][0]
        if j==0 or released[wp.max(0,j-1)]==1:
            peak[j]=wp.max(peak[j],gap)
            fatigue[j]+=scale*wp.max(0.,gap-elastic)
        p=(x[i]+x[k])*0.5
        x[i]=p
        x[k]=p
    else:
        dx=wp.max(0.,0.23+x[i][0]-x[k][0])
        x[i]-=wp.vec3(0.5*dx,0.,0.)
        x[k]+=wp.vec3(0.5*dx,0.,0.)

@wp.kernel
def fracture(released:wp.array(dtype=int), fatigue:wp.array(dtype=float), toughness:wp.array(dtype=float)):
    i=wp.tid()
    if fatigue[i]>=toughness[i]:
        released[i]=1

def smooth(x):
    a=min(1.,max(0.,x))
    return a*a*(3.-2.*a)

def simulate(args,out):
    rng=np.random.default_rng(4588)
    m,n=49,25
    width=196.
    length=196.
    path=np.linspace(0.,1.,m)
    crack=3.6*np.sin(7.8*path)+2.1*np.sin(18.1*path)+rng.normal(0.,0.34,m)
    X=np.linspace(0.,width/2,n)
    U=np.stack([s*X+(1.-2.*X/width)*crack[:,None] for s in [-1.,1.]])
    V=np.broadcast_to(np.linspace(0.,length,m)[None,:,None],U.shape)
    base=np.stack([U,98.-V,np.zeros_like(U)],-1)
    # Arc-length-preserving puckers in the transverse material coordinate.
    grid=np.linspace(-98.,98.,401)
    a=1.086*np.sin(grid*0.181+0.8+0.38*np.cos(grid*.071))+.092*np.sin(grid*.29)
    def section(u):
        dx=np.cumsum(np.cos(a*(1.-u)))*.49
        dy=np.cumsum(np.sin(a*(1.-u)))*.49
        return np.interp(U,grid,dx-.5*(dx[-1]+dx[0])), np.interp(U,grid,dy-.5*(dy.min()+dy.max()))
    tx,ty=section(0.)
    arc=np.maximum(V-140.,0.)
    angle=np.minimum(arc/16.,np.pi/2.)
    ry=16.*(1.-np.cos(angle))+np.maximum(arc-8.*np.pi,0.)
    rz=165.-np.minimum(V,140.)-16.*np.sin(angle)
    P=np.stack([tx,ty+ry,rz],-1).reshape(-1,3).astype('f')
    def array(a,dt=wp.float32):return wp.array(np.ascontiguousarray(a),dtype=dt)
    pos=array(P,wp.vec3)
    prev=wp.zeros_like(pos)
    vel=wp.zeros_like(pos)
    free=np.ones(U.shape,dtype='f')
    free[:,:2,7:12]=0.
    wt=array(free.ravel())
    goal=array(P,wp.vec3)
    rest=base.reshape(-1,3)
    bonded=wp.zeros(m,dtype=wp.int32)
    damage=wp.zeros(m,dtype=wp.float32)
    peak=wp.zeros(m,dtype=wp.float32)
    impulse=wp.zeros(len(P),dtype=wp.float32)
    clk=wp.zeros(1,dtype=wp.float32)
    cap=array(args.toughness*rng.uniform(0.73,1.25,m))
    ids=np.arange(2*m*n,dtype=np.int32).reshape(2,m,n)
    bars=[]; bends=[]
    for axis in [1,2]:
        q=ids.swapaxes(2,axis)
        for i in range(2):
            u=q[:,:,i:-1:2].ravel()
            v=q[:,:,i+1::2].ravel()
            bars.append((array(np.stack([u,v],1),wp.vec2i),array(np.linalg.norm(rest[u]-rest[v],axis=1)),1.))
        for i in range(3):
            u=q[:,:,i:-2:3].ravel()
            v=q[:,:,i+1:-1:3].ravel()
            r=q[:,:,i+2::3].ravel()
            xx,yy=rest[v,0],rest[v,1]
            mem=np.zeros(len(v))
            if axis==2:
                phase=xx*.181+.8+.38*np.cos(xx*.071)+.0027*yy+.24*np.sin(.05*yy+xx*.048)
                mem=(1.41*np.cos(phase)+.48*np.cos(.38*xx-.014*yy)+.17*np.sin(.635*xx+.1*yy))*np.sign(rest[r,0]-rest[u,0])
            bends.append((array(np.stack([u,v,r],1),wp.vec3i),array(mem)))
    for q in (ids,ids[:,:,::-1]):
        for i in range(2):
            u=q[:,i:-1:2,:-1].ravel()
            v=q[:,i+1::2,1:].ravel()
            bars.append((array(np.stack([u,v],1),wp.vec2i),array(np.linalg.norm(rest[u]-rest[v],axis=1)),0.83))
    sub=48;it=13
    h=1./(24.*sub)
    def step():
        wp.launch(predict,len(P),inputs=[pos,vel,prev,wt,goal,h,clk])
        for _ in range(it):
            for e,mem in bends:wp.launch(flex,len(e),inputs=[pos,wt,e,mem,args.bend])
            for e,l,k in bars:wp.launch(distance,len(e),inputs=[pos,wt,e,l,k])
            wp.launch(join,m,inputs=[pos,n,m,bonded,damage,h/it,peak,args.elastic])
            wp.launch(contact,len(P),inputs=[pos,prev,impulse])
        wp.launch(fracture,m,inputs=[bonded,damage,cap])
        wp.launch(finish,len(P),inputs=[pos,prev,vel,h])
    if wp.get_device().is_cuda:
        with wp.ScopedCapture() as capture:
            step()
        def advance():
            wp.capture_launch(capture.graph)
    else:
        advance = step
    states=[]; opened=[]; contacts=[]; peaks=[]; ds=[]
    s=np.array([-1.,1.])[:,None,None]
    # Drivers act only on twenty pinched samples. No sheet motion is prescribed.
    for frame in range(-20,288):
        impulse.zero_()
        for tick in range(sub):
            t=max(0.,(frame+tick/sub)/24.)
            pull=smooth((t-.15)/3.42)
            spread=smooth((t-2.95)/1.82)
            rip=smooth((t-4.70)/5.32)
            finishpull=smooth((t-9.24)/1.93)
            release=smooth((t-10.5)/1.5)
            x,y=section(0.96*spread)
            roll=s*(0.08*pull+0.18*rip)+0.13*np.sin(3.05*t)*pull
            ca=np.cos(roll);sa=np.sin(roll)
            dx=x-s*36.
            rise=165.+159.*pull+(7.*np.sin(2.8*t)+2.8*np.sin(4.6*t))*pull+s*pull*(3.6*np.sin(2.17*t+0.5)+10.*rip)-13.*release
            swing=pull*(4.7*np.sin(4.1*t)+5.*np.sin(2.9*t))
            pitch=s*(0.13*pull-0.31*rip)+0.1*pull*np.sin(2.7*t)
            gx=x+dx*(ca*np.cos(pitch)-1.)+V*np.sin(pitch)+s*(53.*rip+11.*finishpull-5.*release)+4.*pull*np.sin(2.3*t)
            gy=y+dx*sa+s*pull*(3.*np.sin(3.*t)-11.*rip)+swing
            gz=rise-V*np.cos(pitch)+dx*np.sin(pitch)
            g=np.stack([gx,gy,gz],-1)
            goal.assign(g.reshape(-1,3).astype('f'))
            clk.assign(np.array([t],dtype='f'))
            advance()
        if frame<0:continue
        current=pos.numpy().reshape(base.shape).copy()
        states.append(current)
        opened.append(bonded.numpy().copy())
        peaks.append(peak.numpy().copy())
        ds.append(damage.numpy().copy())
        contacts.append(impulse.numpy().reshape(U.shape).copy())
        if frame%12==0 or frame==287:
            print(frame,opened[-1].sum(),'bounds',current.reshape(-1,3).min(0).round(1),current.reshape(-1,3).max(0).round(1),'peak',peak.numpy().max(),'damage',damage.numpy().max(),'contact',np.sum(contacts[-1]>0),flush=True)
    np.savez(out/'states.npz',xyz=states,rest=base,opened=opened,damage=ds,capacity=cap.numpy(),peak=peaks,fps=24,contact=contacts,free=free)
    return dict(seed=4588,substeps=sub,iterations=it,grid=[2,m,n],width=width,length=length,broken=list(map(int,np.sum(opened,1))))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--toughness',type=float,default=.041)
    p.add_argument('--elastic',type=float,default=.018)
    p.add_argument('--bend',type=float,default=.035)
    a=p.parse_args()
    out=Path(a.run)
    out.mkdir(parents=True,exist_ok=False)
    rec=simulate(a,out)
    rec.update({k:v for k,v in vars(a).items() if k != "run"})
    rec.update(warp=wp.__version__,device=wp.get_device().name,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'settings.json').write_text(json.dumps(rec,indent=2))

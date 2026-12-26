"""Reduced-order air impingement and particle transport, PBD fiber bundle."""
from layout import keys
import numpy as np, warp as w, sys, json, os, pathlib
P=pathlib.Path
OUT=P(sys.argv[1])
OUT.mkdir(parents=True,exist_ok=False)
N=19500
B=1152
H=12
F=168
fps=24
sub=12
dt=1/(fps*sub)
V=w.vec3
w.init()
w.set_module_options({"max_unroll":4, "enable_backward":False})
w.set_device(os.environ.get("PHYSSTUDIO_DEVICE", "cuda:0"))
@w.func
def jet(p:V,x:V,flow:float,t:float):
    r=p-x
    a=V(0.756,0.,-0.655)
    u=w.dot(a,r)
    if u<0.:
        return V(0.)
    rr=r-u*a
    d=5.4+0.35*u
    g=w.exp(-w.dot(rr,rr)/(d*d))
    hit=x[0]+1.154*x[2]
    dx=p[0]-hit
    s=w.max(dx,0.)
    dy=r[1]
    sigma=13.5+s*0.177
    q=w.max(p[2],0.)
    wall=w.exp(-dy*dy/(sigma*sigma)-q*q/(35.*35.)-w.min(dx,0.)*w.min(dx,0.)/210.)
    turn=w.clamp(1.-q/11.,0.,1.)
    adv=w.exp(-s/157.)*wall
    jitter=w.sin(0.19*dy+0.13*dx-24.*t)*w.cos(0.091*dy+19.*t)
    return flow*(g*(1.-turn)*a+adv*V(0.86,0.46*dy/sigma+0.12*jitter,0.255+0.219*jitter-0.003*q))
@w.kernel
def trace(lines:w.array(dtype=V),seeds:w.array(dtype=V),x:V,flow:float,t:float):
    i=w.tid()
    a=seeds[i]
    p=x+V(a[0],a[1],1.154*a[0])
    for j in range(50):
        u=jet(p,x,flow,t)
        p=p+0.0026*u+0.0026*flow*V(a[0]*0.035,a[1]*0.103,a[0]*0.032)
        p[2]=w.max(p[2],0.44)
        lines[50*i+j]=p
@w.func
def floorz(p:V,m:w.array2d(dtype=float)):
    ix=int((p[0]+230.)*4.)
    iy=int((p[1]+65.)*4.)
    if ix>=0 and ix<1240 and iy>=0 and iy<520:
        return m[ix,iy]
    return -21.
@w.kernel
def hair(x:w.array(dtype=V),old:w.array(dtype=V),roots:w.array(dtype=V),direction:w.array(dtype=V),length:w.array(dtype=float),base:V,m:w.array2d(dtype=float),step:float):
    i=w.tid()
    n=i*13
    h=length[i]/12.
    for j in range(13):
        k=n+j
        p=x[k]
        v=0.72*(p-old[k])
        old[k]=p
        q=p+v+V(0.,0.,-9800.*step*step)
        if j<2:
            q=base+roots[i]+float(j)*h*direction[i]
        x[k]=q
    for it in range(36):
        for j in range(2,13):
            k=n+j
            u=x[k]-x[k-1]
            prev=w.normalize(x[k-1]-x[k-2])
            tangent=w.normalize(u)
            # No sharp folds inside a packed brush. Project onto a cone
            # around the upstream link, then blend weakly toward rest.
            c=w.dot(prev,tangent)
            if c<0.968912:
                tangent=0.968912*prev+0.247404*w.normalize(tangent-c*prev)
            if tangent[0]>-0.08:
                tangent[0]=-0.08
                tangent=w.normalize(tangent)
            if tangent[2]>0.05:
                tangent[2]=0.05
                tangent=w.normalize(tangent)
            err=0.993*(u-h*tangent)+0.007*(u-h*direction[i])
            alpha=w.select(j==2,0.5,1.)
            x[k-1]=x[k-1]+(1.-alpha)*err
            x[k]=x[k]-alpha*err
            if j<12:
                x[k]=x[k]+0.040*(x[k-1]+x[k+1]-2.*x[k])
            p=x[k]
            top=floorz(p,m)+0.125
            if p[2]<top:
                disp=p-old[k]
                disp[2]=0.
                p=p-w.min(0.36*(top-p[2]),w.length(disp))*w.normalize(disp)
                p[2]=top
                x[k]=p
@w.kernel
def advect(x:w.array(dtype=V),v:w.array(dtype=V),typ:w.array(dtype=V),nozzle:V,flow:float,kind:int,grid:w.uint64,br:w.array(dtype=V),old:w.array(dtype=V),m:w.array2d(dtype=float),step:float,t:float):
    i=w.tid()
    p=x[i]
    u=v[i]
    a=typ[i]
    r=a[0]
    if kind==0:
        air=jet(p,nozzle,flow,t)
        u=u+(air-u)*(1.-w.exp(-a[1]*step))
    else:
        u=u*w.exp(-step*0.3*a[1])
        if w.abs(p[0]-nozzle[0])<49. and w.abs(p[1]-nozzle[1])<29.:
            query=w.hash_grid_query(grid,p,1.4)
            nearest=float(1.4)
            k=int(-1)
            for j in query:
                d=w.length(br[j]-p)
                if d<nearest:
                    nearest=d
                    k=j
            if k>=0:
                vel=(br[k]-old[k])/step
                outward=w.normalize(p-br[k])
                if w.length(vel)>1.:
                    contact=vel+outward*(w.max(0.,0.95-nearest)*95.)
                    contact[2]=w.max(contact[2],0.07*w.length(vel))
                    if vel[0]>12.:
                        contact[0]=contact[0]+(0.2+a[2])*vel[0]
                        contact[1]=contact[1]+55.*w.sin(74.93*float(i))
                        contact[2]=contact[2]+a[2]*100.
                    u=0.32*u+0.68*contact
    u[2]=u[2]-step*2700.
    if w.length(u)>1050.:
        u=1050.*w.normalize(u)
    q=p+step*u
    z=floorz(q,m)+r
    if q[2]<z:
        if z-p[2]>0.6:
            q[0]=p[0]
            q[1]=p[1]
            u[0]=-0.15*u[0]
            u[1]=-0.15*u[1]
            z=floorz(p,m)+r
        q[2]=z
        u[2]=w.max(0.,-0.16*u[2]-3.)
        speed=w.length(u)
        friction=step*(950.+630.*a[2])
        u=u-w.min(friction,speed)*w.normalize(u)
    x[i]=q
    v[i]=u

def ease(x):
    x=min(1.,max(0.,x))
    return x*x*(3.-2.*x)
def pose(t,brush):
    if brush:
        y=[27,0,-27]
        j=min(2,int(t/2.25))
        f=t-j*2.25
        g=ease((f-1.58)/0.65) if j<2 else 0.
        x=-57+162*ease((f-.18)/1.43)-162*g
        z=42-15*ease(f/.28)+15*ease((f-1.49)/.3)
        return (x,y[j]-27*g+2*np.sin(t*4),z),0.,0.
    j=min(3,int(t/1.65))
    f=t-j*1.65
    y=35-23*j-23*(ease((f-1.1)/.55) if j<3 else 0.)
    x=-44+25*ease((f-.27)/.85)-25*ease((f-1.16)/.49)
    z=24-10*ease(f/.37)+10*ease((f-1.15)/.5)
    q=float(np.clip((f-.25)/.77,0.,1.))
    s=0.5*(1.-np.cos(np.pi*q))-ease((f-1.09)/.49)
    volume_rate=(17475.+2675.*s)*0.5*np.pi/.77*np.sin(np.pi*q)
    flow=0.620*volume_rate/(np.pi*2.5**2)
    return (x,y,z),s,flow
grid=w.HashGrid(96,64,32)
rng=np.random.default_rng(1168)
xx,yy=np.mgrid[0:1240,0:520]
xx=xx*.25-230+.125
yy=yy*.25-65+.125
M=np.where((np.abs(yy)<63)&(xx>-221)&(xx<76),-9.,-21.).astype('f')
for a,b,c,_ in keys():
    dx=np.abs(xx-a)-.5*c+1.8
    dy=np.abs(yy-b)-5.95
    dist=np.hypot(np.maximum(dx,0.),np.maximum(dy,0.))-1.8
    M=np.maximum(M,np.where(dist<=0.,0.,np.maximum(-9.,-dist*8.))).astype('f')
m=w.array(M,dtype=float)
centers=rng.uniform([-37,-38],[49,39],(135,2))
xy=centers[rng.integers(0,len(centers),N)]+rng.normal(size=(N,2))*rng.uniform(1,11,(N,1))
i,j=np.clip(((xy+[230,65])*4.).astype(int),[0,0],[1239,519]).T
rad=np.clip(rng.lognormal(-2.06,.46,N),.068,.40)
p0=np.c_[xy,M[i,j]+rad]
typ=w.array(np.c_[rad, np.clip(11./rad,27.,108.),rng.random(N)],dtype=V)
seeds=w.array(rng.uniform(-1.,1.,(52,3)),dtype=V)
lines=w.zeros(52*50,dtype=V)
roots=np.c_[rng.uniform(-4.,4.,B),rng.uniform(-17.,17.,B),np.zeros(B)]
direc=np.c_[-.265+roots[:,0]*.023,roots[:,1]*.007,-np.ones(B)]+rng.normal(0,.022,(B,3))
direc=direc/np.linalg.norm(direc,axis=1,keepdims=True)
length=rng.uniform(33.,35.,B)
br0=(np.array(pose(0,1)[0])+roots)[:,None,:]+(length[:,None]*direc)[:,None,:]*np.linspace(0,1,H+1)[None,:,None]
br=w.array(br0.reshape((-1,3)),dtype=V)
old=w.clone(br)
R,D,L=w.array(roots,dtype=V),w.array(direc,dtype=V),w.array(length,dtype=float)
grid.build(br,1.4)
for b,name in enumerate(['blower','brush','baseline']):
    if name not in (sys.argv[2], 'baseline'):
        continue
    x=w.array(p0,dtype=V)
    v=w.zeros(N,dtype=V)
    xs,bs,ps=[],[],[]
    for count in range((F-1)*sub+1):
        t=count*dt
        pos,s,flow=pose(t,b)
        base=V(*pos)
        if b==2:
            pos,s,flow=(0.,0.,110.),0.,0.
            base=V(*pos)
        if b==1:
            w.launch(hair,B,[br,old,R,D,L,base,m,dt])
            grid.build(br,1.4)
        w.launch(advect,N,[x,v,typ,base,flow,b%2,grid.id,br,old,m,dt,t])
        if count%sub==0:
            if not b:
                w.launch(trace,52,[lines,seeds,base,flow,t])
            xs.append(x.numpy().copy())
            bs.append((br if b==1 else lines).numpy().copy())
            ps.append([*pos,s,flow])
    xs=np.array(xs)
    bs=np.array(bs)
    assert np.isfinite(xs).all() and np.isfinite(bs).all()
    np.savez(OUT/(name+'.npz'),x=xs,geom=bs,pose=ps,radius=rad)
    remain=((xs[:,:,2]>-1)&(xs[:,:,2]<1)&(xs[:,:,0]<71)).sum(1)
    stats=dict(backend=w.__version__,fps=fps,substeps=sub,seed=1168,frames=F,n=N,remaining=remain.tolist(),sky=(xs[:,:,2]>2).sum(1).tolist(),offboard=(xs[:,:,0]>76).sum(1).tolist())
    if b==1:
        dev=bs.reshape(F,B,H+1,3)
        stats['length_percentiles']=np.percentile(np.linalg.norm(np.diff(dev,axis=2),axis=-1)/(length[None,:,None]/H),[0,1,10,50,90,99,100]).tolist()
        print(stats['length_percentiles'])
    (OUT/(name+'.json')).write_text(json.dumps(stats,indent=2))
    print(name,remain[::8],max(stats['sky']),stats['offboard'][-1],flush=True)

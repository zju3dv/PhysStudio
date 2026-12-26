"""Conservative chart-based condensation and mechanical wiping on CUDA."""
import os, sys, json, hashlib, time, math
from pathlib import Path
import numpy as np
import warp as wp
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from model import SCENES, LENGTH, FRAMES, FPS, N, pose, radius

@wp.func
def wrap(x: float, L: float, sc: int):
    if sc==0:
        return x-L*wp.floor(x/L+0.5)
    return x

@wp.func
def cell(i: int,j: int,n: int,sc: int):
    x=i
    if sc==0:
        x=(i+n)%n
    if x<0 or x>=n or j<0 or j>=n:
        return -1
    return x+n*j

@wp.func
def splat(idx:int,dst:wp.array(dtype=float),lost:wp.array(dtype=float),x:float,y:float,q:float,L:float,n:int,sc:int):
    u=(x/L+0.5)*float(n)-0.5
    v=(y/L+0.5)*float(n)-0.5
    a=int(wp.floor(u))
    b=int(wp.floor(v))
    for k in range(4):
        i=a+k%2
        j=b+k/2
        w=q*(1.0-wp.abs(u-float(i)))*(1.0-wp.abs(v-float(j)))
        m=cell(i,j,n,sc)
        if m<0:
            wp.atomic_add(lost,idx,w)
        else:
            wp.atomic_add(dst,m,w)

@wp.func
def bead_radius(q:float):
    # Spherical cap with height 0.70 times footprint radius
    return wp.pow(wp.max(0.0,q)*0.78175,0.33333333)

@wp.func
def boundary(x:float,y:float,sc:int,p:wp.vec4):
    # Vector to nearest exit of the compression patch + normalised load
    if sc==1 and p[2]>0.0:
        u=x-p[0]
        v=y-p[1]
        r=wp.sqrt(u*u+v*v)
        if r<p[2]:
            l=(p[2]+0.22-r)/wp.max(0.00001,r)
            return wp.vec3(u*l,v*l,wp.min(1.0,(p[2]-r)*1.8))
    if sc==2:
        u=wp.cos(p[2])
        v=wp.sin(p[2])
        a=x*u-(y-p[1])*v
        b=x*v+(y-p[1])*u
        if wp.abs(a)<2.25 and b>80.0 and b<525.0:
            d=2.68*p[3]-a
            return wp.vec3(u*d,-v*d,1.0)
    return wp.vec3(0.0)

@wp.kernel
def film_step(src:wp.array(dtype=float),dst:wp.array(dtype=float),
              metric:wp.array(dtype=wp.vec3),supply:wp.array(dtype=float),
              losses:wp.array(dtype=float),L:float,n:int,sc:int,dt:float,
              cond:float,grav:float,p:wp.vec4):
    i=wp.tid()
    h=L/float(n)
    x=(float(i%n)+0.5)*h-L*0.5
    y=(float(i/n)+0.5)*h-L*0.5
    m=metric[i/n]
    area=h*h*m[0]*m[1]
    add=dt*cond*area*m[2]*(1.0+0.14*wp.sin(0.27*x+0.13*y)*wp.sin(0.09*y)+0.11*wp.cos(x*0.071-y*0.15))
    supply[i]+=add
    q=src[i]+add
    thick=q/area
    # Lubrication velocity rho*g*h^2/(3*mu), softened at high Re
    speed=grav*wp.min(84.0,3250.0*thick*thick)/(m[1]*m[1])
    b=boundary(x,y,sc,p)
    push=float(0.0)
    if b[2]>0.0:
        residual=0.00022*(1.0+0.51*wp.sin((x-p[0])*7.9+(y-p[1])*4.73))
        if sc==2:
            r=wp.sqrt(x*x+(y-p[1])*(y-p[1]))
            residual=0.0011*(1.0+0.72*wp.sin(3.6*r)+0.23*wp.sin(r*0.8))
        push=wp.max(0.0,q-area*residual)*b[2]
        if push>0.0:
            if sc==2:
                # Spread the bow wave in front of the lip. Integrate a
                # triangular wedge in the direction of the imposed pressure.
                width=wp.min(15.0,2.0+3.1*wp.sqrt(thick))
                for k in range(8):
                    off=(float(k)+0.5)*width*0.125*p[3]
                    splat(i,dst,losses,x+b[0]+wp.cos(p[2])*off,y+b[1]-wp.sin(p[2])*off,push*(8.0-float(k))/36.0,L,n,sc)
            else:
                splat(i,dst,losses,x+b[0],y+b[1],push,L,n,sc)
    rest=q-push
    # Downhill conservative upwind flux + lateral spreading
    f=wp.min(0.85,speed*dt/h)
    d=wp.min(0.035,dt*(0.05+wp.min(2.0,thick*8.0))/(h*h*m[0]*m[0]))
    wp.atomic_add(dst,i,rest*(1.0-f-2.0*d))
    for k in range(3):
        j=cell(i%n+k-1,i/n-(1-wp.abs(k-1)),n,sc)
        flux=rest*d
        if k==1:
            flux=rest*f
        if j<0:
            losses[i]+=flux
        else:
            wp.atomic_add(dst,j,flux)

@wp.kernel
def relax_ridge(src:wp.array(dtype=float),dst:wp.array(dtype=float),losses:wp.array(dtype=float),L:float,n:int):
    # Explicit pressure spreading of deep piles, retaining the thin residual.
    # Each face flux is proportional to the difference of excess depths.
    i=wp.tid()
    h=L/float(n)
    excess=wp.max(0.0,src[i]-h*h*0.95)
    wp.atomic_add(dst,i,src[i]-0.8*excess)
    if excess>0.0:
        for k in range(9):
            if k!=4:
                j=cell(i%n+k%3-1,i/n+k/3-1,n,2)
                if j>=0:
                    wp.atomic_add(dst,j,excess*0.1)
                else:
                    losses[i]+=excess*0.1

@wp.kernel
def advance(a:wp.array(dtype=wp.vec4),site:wp.array(dtype=wp.vec4),
            wet:wp.array(dtype=float),metric:wp.array(dtype=wp.vec3),
            film:wp.array(dtype=float),loss:wp.array(dtype=float),
            added:wp.array(dtype=float),removed:wp.array(dtype=float),
            L:float,n:int,sc:int,dt:float,t:float,grav:float,
            hysteresis:float,rate:float,p:wp.vec4):
    i=wp.tid()
    s=site[i]
    if t<s[0]:
        return
    v=a[i]
    x=v[0]
    y=v[1]
    q=v[2]
    vel=v[3]
    row=wp.clamp(int((y/L+0.5)*float(n)),0,n-1)
    m=metric[row]
    if t==s[0]:
        q=s[1]
        added[i]+=q
    if q<=0.0:
        return
    growth=rate*dt*s[2]*m[2]
    q+=growth
    added[i]+=growth
    r=bead_radius(q)
    b=boundary(x,y,sc,p)
    if b[2]>0.0:
        if sc==2:
            # Flatten the cap across its physical footprint against the lip.
            # A point deposit of a freshly merged drop can be tens of cells deep.
            u=wp.cos(p[2])
            blade_sin=wp.sin(p[2])
            for j in range(10):
                for k in range(10):
                    width=wp.max(0.67,r)*2.65
                    along=(float(j)-4.5)*0.1*width
                    across=(float(k)+0.5)*0.1*width*p[3]
                    splat(i,film,loss,x+b[0]+across*u+along*blade_sin,y+b[1]-across*blade_sin+along*u,q*0.01,L,n,sc)
        else:
            splat(i,film,loss,x+b[0],y+b[1],q,L,n,sc)
        removed[i]+=q
        a[i]=wp.vec4(x,y,0.0,0.0)
        return
    # Gravity competes with a spatially heterogeneous contact-line force
    slope=1.0/m[1]
    drive=grav*slope*r*r
    pin=s[3]*(1.0+0.17*wp.sin(x*1.6+y*0.72)+0.08*wp.sin(y*2.9))
    if vel>0.45:
        pin*=1.0-0.52*hysteresis
    accel=1750.0*(drive-pin)/wp.max(0.01,r*r)-13.0*vel
    vel=wp.clamp(vel+dt*accel,0.0,118.0)
    if vel>0.0:
        ds=vel*dt
        tail=wp.min(q*0.08,ds*r*0.039)
        splat(i,film,loss,x,y,tail,L,n,sc)
        q-=tail
        y-=ds*slope
        x=wrap(x+ds*(0.086*wp.sin(y*0.52+wet[i])+0.04*wp.sin(y*1.38+x))/m[0],L,sc)
    if y< -0.5*L or wp.abs(x)>0.5*L:
        loss[i]+=q
        q=0.0
    a[i]=wp.vec4(x,y,q,vel)

@wp.func
def priority(q:float,i:int):
    return int(wp.min(30000.0,bead_radius(q)*2500.0))*65536+i

@wp.kernel
def bins(a:wp.array(dtype=wp.vec4),grid:wp.array(dtype=int),L:float,n:int,sc:int):
    i=wp.tid()
    v=a[i]
    if v[2]>0.0:
        u=int((v[0]/L+0.5)*float(n))
        w=int((v[1]/L+0.5)*float(n))
        k=priority(v[2],i)
        span=int(bead_radius(v[2])*float(n)*2.9/L)
        for j in range(-span,span+1):
            for l in range(-span,span+1):
                m=cell(u+j,w+l,n,sc)
                if m>=0:
                    wp.atomic_max(grid,m,k)

@wp.kernel
def targets(a:wp.array(dtype=wp.vec4),grid:wp.array(dtype=int),parent:wp.array(dtype=int),
            metric:wp.array(dtype=wp.vec3),L:float,n:int,res:int,sc:int):
    i=wp.tid()
    v=a[i]
    parent[i]=i
    if v[2]<=0.0:
        return
    u=int((v[0]/L+0.5)*float(n))
    w=int((v[1]/L+0.5)*float(n))
    best=priority(v[2],i)
    m=metric[wp.clamp(int((v[1]/L+0.5)*float(res)),0,res-1)]
    r=bead_radius(v[2])
    for j in range(9):
        c=cell(u+j%3-1,w+j/3-1,n,sc)
        if c>=0:
            key=grid[c]
            if key>best:
                b=key%65536
                z=a[b]
                dx=wrap(z[0]-v[0],L,sc)*m[0]
                dy=(z[1]-v[1])*m[1]
                limit=(r+bead_radius(z[2]))*0.98
                if dx*dx+dy*dy<limit*limit:
                    parent[i]=b
                    best=key

@wp.kernel
def collect(a:wp.array(dtype=wp.vec4),parent:wp.array(dtype=int),
            sums:wp.array(dtype=float),count:wp.array(dtype=int),L:float,sc:int):
    i=wp.tid()
    b=parent[i]
    if i!=b and parent[b]==b:
        v=a[i]
        z=a[b]
        wp.atomic_add(sums,4*b,wrap(v[0]-z[0],L,sc)*v[2])
        wp.atomic_add(sums,4*b+1,(v[1]-z[1])*v[2])
        wp.atomic_add(sums,4*b+2,v[2])
        wp.atomic_add(sums,4*b+3,v[3]*v[2])
        count[i]+=1

@wp.kernel
def combine(a:wp.array(dtype=wp.vec4),parent:wp.array(dtype=int),sums:wp.array(dtype=float),L:float,sc:int):
    i=wp.tid()
    b=parent[i]
    v=a[i]
    if b!=i and parent[b]==b:
        a[i]=wp.vec4(v[0],v[1],0.0,0.0)
    elif sums[4*i+2]>0.0:
        q=v[2]+sums[4*i+2]
        a[i]=wp.vec4(wrap(v[0]+sums[4*i]/q,L,sc),v[1]+sums[4*i+1]/q,q,(v[3]*v[2]+sums[4*i+3])/q)

def main(scene,out):
    start=time.monotonic()
    sc=SCENES.index(scene)
    L=LENGTH[sc]
    out=Path(out).resolve()
    assert out.is_dir()
    cfg={k:float(os.getenv("DEW_"+k,str(v))) for k,v in
         dict(GRAVITY=1,HYSTERESIS=1,CONDENSE=1,WIPE=1,MERGE=1,RAIN=1,SEED=8257+sc).items()}
    assert all(x>=0 and math.isfinite(x) for x in cfg.values()) and cfg['HYSTERESIS']<=1
    rng=np.random.default_rng(int(cfg['SEED']))
    wp.init()
    dev='cuda:0'
    wp.set_device(dev)
    assert wp.get_device().is_cuda
    sub=12
    dt=1/(sub*FPS)
    size=N*N
    B=(24500,15200,23500)[sc]
    grid_n=int(L/1.05)
    metric=np.ones((N,3),np.float32)
    if sc==0:
        for j in range(N):
            z=(j+.5)*L/N
            metric[j]=(radius(z)/32,math.hypot(1,(radius(z+.1)-radius(z-.1))*5),
                       .28+.72/(1+math.exp((z-170)/4)))
    metric_gpu=wp.array(metric,dtype=wp.vec3,device=dev)
    def zeros(n,dtype=float):
        return wp.zeros(n,dtype=dtype,device=dev)
    def run(kernel,num,*args):
        wp.launch(kernel,dim=num,inputs=list(args),device=dev)
    points=np.zeros((B,4),np.float32)
    points[:,:2]=rng.uniform(-L*.4999,L*.4999,(B,2))
    start_step=np.floor(rng.uniform(0,sub*FPS*(5.8,4.8,6.0)[sc],B)).astype(int)
    initial=rng.random(B)<(.30,.075,.55)[sc]
    start_step[initial]=0
    # Existing population + activated sites, broad lognormal area of capture.
    cap=rng.lognormal(-.43,.92,B).clip(.03,11)
    rad=np.clip(rng.lognormal(-1.4,.70,B),.064,1.62)
    if sc==0:
        rad=np.minimum(.99,rad*.88)
        rad[~initial]*=.26
    if sc==1:
        rad=np.minimum(.79,rad*.54)
        rad[~initial]*=.38
    if sc==2:
        rad*=1.48
    q=1.279*rad**3
    if sc==2:
        q[~initial]*=cfg['RAIN']
        # Limit input rain footprint for a thin-film rather than splash regime.
        q=np.minimum(q,6.2)
    else:
        q[~initial]*=cfg['CONDENSE']
    pin=rng.uniform(.63,1.38,B)*(.93,1.09,2.44)[sc]
    sites=wp.array(np.stack([start_step,q,cap,pin],1).astype('f'),dtype=wp.vec4,device=dev)
    state=wp.array(points,dtype=wp.vec4,device=dev)
    phase=wp.array(rng.uniform(0,6.28,B).astype('f'),dtype=float,device=dev)
    field= zeros(size)
    dst=zeros(size)
    loss=zeros(size)
    supply=zeros(size)
    added=zeros(B)
    wiped=zeros(B)
    sums=zeros(4*B)
    grid=zeros(grid_n**2,int)
    parent=zeros(B,int)
    count=zeros(B,int)
    fog=(.00068,.0034,.00028)[sc]*cfg['CONDENSE']
    growth=(.014,.004,.008)[sc]*cfg['CONDENSE']
    gravity=cfg['GRAVITY']*(1.,1.,.76)[sc]
    hist=[]
    for frame in range(FRAMES):
        for k in range(sub):
            tick=frame*sub+k
            t=tick*dt
            x,y,r,lift=pose(scene,t)
            if not cfg['WIPE']:
                r=0. if sc!=2 else -1.5
            p=wp.vec4(x,y,r,1. if t<3.02 else -1.)
            # A warm steam pulse decays as the mirror approaches dew point.
            vapor=fog
            if sc==1:
                vapor*=.105+.895*math.exp(-max(0.,t-1.25)/.43)
            dst.zero_()
            run(film_step,size,field,dst,metric_gpu,supply,loss,L,N,sc,dt,vapor,gravity,p)
            field,dst=dst,field
            run(advance,B,state,sites,phase,metric_gpu,field,loss,added,wiped,L,N,sc,dt,float(tick),
                gravity,cfg['HYSTERESIS'],growth,p)
            if sc==2:
                for rep in range(2):
                    dst.zero_()
                    run(relax_ridge,size,field,dst,loss,L,N)
                    field,dst=dst,field
            if cfg['MERGE']:
                grid.zero_()
                sums.zero_()
                run(bins,B,state,grid,L,grid_n,sc)
                run(targets,B,state,grid,parent,metric_gpu,L,grid_n,N,sc)
                run(collect,B,state,parent,sums,count,L,sc)
                run(combine,B,state,parent,sums,L,sc)
        a=state.numpy()
        volume=field.numpy().reshape(N,N)
        assert np.isfinite(a).all() and np.isfinite(volume).all() and volume.min()>=0 and a[:,2].min()>=0
        active=a[:,2]>0
        height=volume/((L/N)**2*(metric[:,0]*metric[:,1])[:,None])
        np.savez(out/f'{frame:04d}.npz',beads=a[active],ids=np.flatnonzero(active).astype('i'),
                 film=height.astype('f'),pose=np.array([x,y,r,lift]),time=t)
        def total(z):
            return float(np.sum(z,dtype=np.float64))
        inp=total(added.numpy())+total(supply.numpy())
        drain=total(loss.numpy())
        vf=total(volume)
        vb=total(a[:,2])
        err=abs(vf+vb+drain-inp)/max(1.e-9,inp)
        assert err<.002,(frame,err)
        hist.append(dict(frame=frame,beads=int(active.sum()),moving=int((a[:,3]>.5).sum()),
                         merges=int(count.numpy().sum()),in_mm3=inp,out_mm3=drain,film_mm3=vf,beads_mm3=vb,
                         wiped_bead_mm3=total(wiped.numpy()),max_h_mm=float(height.max()),
                         mean_h_mm=float(height.mean()),relative_mass_error=err))
        if frame%24==0:
            print(hist[-1],flush=True)
    meta=dict(scene=scene,device=str(wp.get_device().name),warp=getattr(wp,'__version__','unknown'),
              solver='CUDA chart film and spherical caps',config=cfg,dt=dt,grid=N,side_mm=L,frames=FRAMES,
              fps=FPS,film_initial_source_mm_s=fog,bead_source_mm3_s=growth,elapsed_s=time.monotonic()-start,
              max_relative_mass_error=max(d['relative_mass_error'] for d in hist),
              sha256={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in ('solve.py','model.py')},
              limitations=['Imposed supersaturation and compressed time scale','Local cap footprints and dominant-bin collision search','Prescribed contact, open drainage, no splashing or air flow'],history=hist)
    (out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(hist[-1],flush=True)

if __name__=='__main__':
    main(*sys.argv[1:])

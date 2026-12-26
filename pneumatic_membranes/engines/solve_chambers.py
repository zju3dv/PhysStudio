"""Gas-filled elastic surfaces. Run with a CUDA build of Warp 1.6 or later."""
from pathlib import Path
import sys, json, os, hashlib
import numpy as np
import warp as wp

V = wp.vec3
A = wp.array
@wp.func
def eye(p: V, cx: float, inner: float, outer: float, h: float):
    r = wp.length(wp.vec2(p[0]-cx,p[1]))
    # Radial and upper bevel of the turned bearing.
    a = wp.max(inner-r,r-outer)
    b = p[2]-h
    return wp.max(wp.max(a,b),(a+b+0.024)*0.707107)

@wp.func
def part(p: V):
    a = eye(p,-0.63,0.215,0.405,0.35)
    b = eye(p,0.72,0.115,0.263,0.285)
    w = 0.169-0.055*p[0]
    u = wp.abs(p[1])
    c = wp.max(wp.abs(p[0]-0.088)-0.467,u-w)
    h = 0.197+wp.clamp((u-w+0.088)*2.0,0.0,0.056)
    c = wp.max(c,p[2]-h)
    return wp.min(wp.min(a,b),c)

@wp.func
def port(q:V):
    r = wp.length(wp.vec2(q[0]+0.63,q[1]))
    return wp.clamp((0.215-r)*32.0,0.0,1.0)

@wp.kernel
def clear(stat:A(dtype=float), gas:A(dtype=float), ctrl:A(dtype=float), h:float):
    gas[0] += h*ctrl[0]
    gas[1] += h
    for k in range(5):
        stat[k]=0.0

@wp.kernel
def geom(x:A(dtype=V), tri:A(dtype=wp.vec3i), area:A(dtype=V), stat:A(dtype=float), scene:int):
    i = wp.tid()
    t=tri[i]
    p=x[t[0]]
    q=x[t[1]]
    r=x[t[2]]
    n=wp.cross(q-p,r-p)*0.5
    area[i]=n/3.0
    c=(p+q+r)/3.0
    dv=n[2]*c[2]
    wp.atomic_add(stat,0,dv)
    if scene==0:
        wp.atomic_add(stat,1,dv*port(c))

@wp.kernel
def pressure(stat:A(dtype=float),gas:A(dtype=float),ctrl:A(dtype=float),solid:float,scene:int):
    v=wp.max(0.008,stat[0]-solid-ctrl[4]*stat[1])
    p=wp.clamp((gas[0]-ctrl[3])/v-520.0,-200.0,280.0)
    if scene==0:
        # One isolated pocket in the crank eye. The seal engages on evacuation.
        pp=wp.clamp(ctrl[3]/wp.max(0.001,stat[1])-520.0,-200.0,150.0)
        stat[3]=(pp-p)*ctrl[4]
    if gas[1]>=0.0:
        p=0.0
    stat[2]=p

@wp.kernel
def load(tri:A(dtype=wp.vec3i),x:A(dtype=V),area:A(dtype=V),f:A(dtype=V),stat:A(dtype=float),scene:int):
    i=wp.tid()
    t=tri[i]
    p=stat[2]
    if scene==0:
        p+=stat[3]*port((x[t[0]]+x[t[1]]+x[t[2]])/3.0)
    for k in range(3):
        wp.atomic_add(f,t[k],area[i]*p)

@wp.kernel
def springs(x:A(dtype=V),u:A(dtype=V),f:A(dtype=V),edges:A(dtype=wp.vec2i),rest:A(dtype=float),
            stiffness:float, visc:float, split:A(dtype=float),gas:A(dtype=float)):
    i=wp.tid()
    if gas[1]<split[i]:
        a=edges[i][0]
        b=edges[i][1]
        d=x[b]-x[a]
        n=wp.normalize(d)
        dl=wp.length(d)-rest[i]
        force=stiffness*dl
        if dl<0.0:
            force=force*0.28
        val=n*(force+visc*wp.dot(u[b]-u[a],n))
        wp.atomic_add(f,a,val)
        wp.atomic_sub(f,b,val)

@wp.kernel
def flex(x:A(dtype=V),f:A(dtype=V),nx:int,ny:int,k:float):
    i=wp.tid()
    if i%nx>0 and i%nx<nx-1 and i>=nx and i<nx*(ny-1):
        for j in range(2):
            d=1+j*(nx-1)
            val=(x[i+d]+x[i-d]-2.0*x[i])*k
            wp.atomic_add(f,i,2.0*val)
            wp.atomic_sub(f,i+d,val)
            wp.atomic_sub(f,i-d,val)

@wp.kernel
def advance(x:A(dtype=V),u:A(dtype=V),f:A(dtype=V),mass:A(dtype=float),
        h:float,drag:float,scene:int,gas:A(dtype=float),stat:A(dtype=float),weight:A(dtype=float)):
    i=wp.tid()
    m=mass[i]
    if m>0.0:
        g=0.0
        if scene==1:
            g=0.75
            if gas[1]>=0.0:
                g=5.2
        v=(u[i]+(f[i]/m-V(0.0,0.0,g))*h)/(1.0+h*drag)
        p=x[i]+h*v
        if scene==0 and p[2]<0.37:
            d=part(p)
            if d<0.010:
                dx=V(0.001,0.0,0.0)
                dy=V(0.0,0.001,0.0)
                dz=V(0.0,0.0,0.001)
                n=wp.normalize(V(part(p+dx)-part(p-dx),part(p+dy)-part(p-dy),part(p+dz)-part(p-dz)))
                p=p+(0.010-d)*n
                v=v-wp.min(0.0,wp.dot(v,n))*n
                v*=0.91
        if scene!=0:
            center=V(0.965,0.0,1.39)
            radius=0.098
            speed=0.0
            if scene==2:
                center=V(0.0,0.0,weight[0])
                radius=0.505
                speed=weight[1]
            d=wp.length(p-center)
            if d<radius:
                n=wp.normalize(p-center)
                p=center+n*radius
                impulse=wp.max(0.0,speed*n[2]-wp.dot(v,n))
                v=v+n*impulse
                wp.atomic_add(stat,4,-impulse*m*n[2])
        if p[2]<0.006:
            p=V(p[0],p[1],0.006)
            v=V(v[0]*0.9,v[1]*0.9,wp.max(0.0,v[2]))
        x[i]=p
        u[i]=v
    f[i]=V(0.0,0.0,0.0)

@wp.kernel
def plunger(weight:A(dtype=float),stat:A(dtype=float),ctrl:A(dtype=float),h:float,wmass:float):
    z=weight[0]
    v=weight[1]
    if ctrl[1]>0.0:
        v=v+stat[4]/wmass-6.0*h
        v=v/(1.0+0.46*h)
        if ctrl[2]>0.0:
            v+=h*(43.0*(ctrl[2]-z)-9.0*v+6.0)
        z+=v*h
        if z<0.53:
            z=0.53
            v=wp.max(0.0,v)
        weight[0]=z
        weight[1]=v

def ico():
    from scipy.spatial import ConvexHull
    # Golden rectangles.
    v=np.concatenate([np.roll(np.array([[0.,a,1.618033989*b] for a in [-1,1] for b in [-1,1]]),j,axis=1) for j in range(3)])
    v=v/np.linalg.norm(v,axis=1)[:,None]
    t=ConvexHull(v).simplices
    for _ in range(5):
        e=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=-1).reshape(-1,2)
        e,idx=np.unique(e,axis=0,return_inverse=True)
        d,f,g=(idx.reshape(-1,3)+len(v)).T
        a,b,c=t.T
        mid=v[e].mean(axis=1)
        v=np.vstack([v,mid/np.linalg.norm(mid,axis=1)[:,None]])
        t=np.vstack([np.stack(s,1) for s in [(a,d,g),(b,f,d),(c,g,f),(d,f,g)]])
    a,b,c=v[t].transpose(1,0,2)
    mask=np.sum(a*np.cross(b,c),1)<0
    t[mask]=t[mask,::-1]
    return v,t

def grid(nx,ny,L,W,H):
    Y,X=np.mgrid[-1:1:complex(ny),-1:1:complex(nx)]
    z=H*((1-X**2)*(1-Y**2))**0.72
    z+=0.001*np.random.default_rng(113).normal(size=z.shape)*z
    v=np.stack([X*L,Y*W,z],2).reshape(-1,3)
    q=np.arange(len(v)).reshape(ny,nx)[:-1,:-1].ravel()
    a,b,c,d=q,q+1,q+nx+1,q+nx
    tri=np.vstack((np.stack([a,b,c],1),np.stack([a,c,d],1)))
    e=np.vstack([np.stack([a,b],1),np.stack([a,d],1),np.stack([a,c],1),np.stack([b,d],1)])
    return v,tri,e

def norms(p): return np.linalg.norm(p,axis=-1)
def smooth(t):
    r=np.clip(t,0.,1.)
    return r*r*(3.-2.*r)
def volume(p,tri):
    a,b,c=p[tri].transpose(1,0,2)
    vol=np.cross(b-a,c-a)[:,2]*(a[:,2]+b[:,2]+c[:,2])/6.
    return vol.sum()

def crank_height(x,y):
    # Independent upper-envelope evaluator, used for displacement and gap checks.
    z=np.zeros_like(x+y)
    for cx,lo,hi,height in [(-.63,.215,.405,.35),(.72,.115,.263,.285)]:
        radius=np.hypot(x-cx,y)
        depth=np.minimum(radius-lo,hi-radius)
        z=np.maximum(z,np.where(depth>=0,height+np.minimum(0,depth-.024),0))
    w=.169-.055*x
    web=np.where((np.abs(x-.088)<=.467)&(np.abs(y)<=w),
                 .197+np.clip((np.abs(y)-w+.088)*2,0,.056),0)
    return np.maximum(z,web)

def displaced():
    X=np.arange(-1.05,1.05,.001)[None,:]+.0005
    Y=np.arange(-.41,.41,.001)[:,None]+.0005
    return crank_height(X,Y).sum()*1.e-6

def main(scene,out):
    sid=['pack','balloon','cushion'].index(scene)
    wp.init()
    wp.set_device('cuda:0')
    sub=[64,80,40][sid]
    dt=1/(24*sub)
    K=[77.,21.,64.][sid]*float(os.getenv('K_SCALE',1.0))
    drag=[8.,3.15,5.][sid]
    dead=displaced() if sid==0 else 0.
    nx,ny,L,W,H=[(151,101,1.35,.9,.69),(0,0,0.,0.,0.),(101,81,1.15,.92,.51)][sid]
    if sid==1:
        unit,t=ico()
        x=unit*0.548+[0.,0.,.566]
        e=np.unique(np.sort(t[:,[[0,1],[1,2],[0,2]]],2).reshape(-1,2),axis=0)
        fixed=unit[:,2]<-.968
        ref=unit*.49
    else:
        x,t,e=grid(nx,ny,L,W,H)
        ref=x.copy()
        fixed=x[:,2]<.0001
        ref[:,2]*=[.54,0.,.18][sid]
        if sid==0:
            ref[:,:2]*=1.024
    rest=norms(ref[e[:,0]]-ref[e[:,1]])
    a,b,c=ref[t].transpose(1,0,2)
    masses=np.zeros(len(x))
    for j in range(3):
        np.add.at(masses,t[:,j],norms(np.cross(b-a,c-a))/6)
    masses[fixed]=0.
    print(scene,len(x),K,rest.min(),masses.max(),flush=True)
    assert dt*np.sqrt(K/masses[masses>0].min())<0.5
    def dev(q,dtype=float):return wp.array(q,dtype=dtype,device='cuda:0')
    pos,tri,edges=dev(x,V),dev(t,wp.vec3i),dev(e,wp.vec2i)
    m,r=dev(masses),dev(rest)
    vel=wp.zeros_like(pos)
    f=wp.zeros_like(pos)
    area=wp.zeros(len(t),dtype=V)
    stat=wp.zeros(5)
    ctrl=wp.zeros(5)
    v0=volume(x,t)-dead
    quota=v0*[539.,535.,546.][sid]
    gas=dev([quota,-100.])
    weight=dev([1.92,0.])
    cut=np.full(len(e),100.,dtype='f')
    split=dev(cut)
    removal=np.full(len(t),100.,dtype='f')
    wm=float(os.getenv('LOAD_MASS','3.5'))
    def run(kernel,n,*args):wp.launch(kernel,dim=n,inputs=list(args),device='cuda:0')
    def step(dt):
        run(clear,1,stat,gas,ctrl,dt)
        run(geom,len(t),pos,tri,area,stat,sid)
        run(pressure,1,stat,gas,ctrl,dead,sid)
        run(load,len(t),tri,pos,area,f,stat,sid)
        run(springs,len(e),pos,vel,f,edges,r,K,0.012,split,gas)
        if sid!=1: run(flex,len(pos),pos,f,nx,ny,.84)
        run(advance,len(pos),pos,vel,f,m,dt,drag,sid,gas,stat,weight)
        if sid==2: run(plunger,1,weight,stat,ctrl,dt,wm)
    wp.load_module(device='cuda:0')
    wp.capture_begin(device='cuda:0')
    for _ in range(8): step(dt)
    graph=wp.capture_end(device='cuda:0')
    slow=.36
    if sid==1:
        wp.capture_begin(device='cuda:0')
        for _ in range(8): step(dt*slow)
        recoil=wp.capture_end(device='cuda:0')
    target=quota
    isolated=0.
    seal_frame=-1
    records=[]
    states=[]
    event=-1
    failure=float(os.getenv('RUPTURE_STRETCH','2.28'))
    pump=float(os.getenv('FLOW_SCALE','1.0'))
    for i in range(144):
        now=i/24.
        if i:
            old=target
            if sid==0:
                target=quota*(max(.04,1.-.943*pump*smooth((now-.22)/5.36)))
            if sid==1 and event<0:
                target=quota*(1.+7.58*pump*smooth((now-.18)/5.28))
            ctrl.assign(np.array([(target-old)*24,float(now>.54),.85+1.05*smooth((now-3.73)/1.16) if now>3.73 else 0.,
                                 isolated,float(isolated>0.)],'f'))
            for _ in range(sub//8):wp.capture_launch(recoil if event>=0 else graph)
        y=pos.numpy()
        s=stat.numpy()
        state=gas.numpy()
        w=weight.numpy()
        assert np.isfinite(y).all() and np.max(np.abs(y))<8.
        strain=norms(y[e[:,0]]-y[e[:,1]])/rest
        tipstretch=0.
        gap=0.
        if sid==0:
            center=y[t].mean(1)
            gap=min((q[:,2]-crank_height(q[:,0],q[:,1])).min() for q in [y,center])
            if not isolated and s[2]<-9 and s[1]>.01:
                isolated=(520.+s[2])*s[1]
                seal_frame=i
        if sid==1 and event>=0:
            gap=norms(y-[.965,0.,1.39]).min()-.098
        if sid==1 and event<0:
            dist=norms(y-[.965,0.,1.39])
            gap=dist.min()-.098
            ids=np.flatnonzero(np.min(dist[e],axis=1)<.115)
            if len(ids):
                idx=ids[np.argmax(strain[ids])]
                tipstretch=strain[idx]
                if tipstretch>failure and gap<.004:
                    event=i
                    # Four branches from the site of maximum tip strain.
                    ax=unit[e[idx,0]]
                    h=np.cross(ax,[0.,0.,1.])
                    h=h/norms(h)
                    j=np.cross(ax,h)
                    u,v,z=unit@h,unit@j,unit@ax
                    th=np.arctan2(v,u)+.32+.15*z
                    sector=(np.searchsorted([-1.92,.07,1.49],th))
                    length=np.arccos(np.clip(z,-1.,1.))
                    def split_time(mesh):
                        d=length[mesh].mean(1)
                        broken=(np.ptp(sector[mesh],axis=1)>0)&(d<2.23)&(unit[mesh,2].mean(1)>-.92)
                        return np.where(broken,d*.113,100.).astype('f')
                    cut=split_time(e)
                    removal=split_time(t)
                    split.assign(cut)
                    gas.assign(np.array([0.,0.],'f'))
                    print('burst',event,tipstretch,flush=True)
        if sid==2:gap=np.min(norms(y-[0.,0.,w[0]]))-.505
        open_shell=event>=0 and i>event
        vol=volume(y,t)
        a,b,c=y[t].astype('d').transpose(1,0,2)
        tet=(a*np.cross(b,c)).sum()/6.
        if not open_shell:
            assert vol>dead and abs(vol-tet)<1.e-4
        assert np.max(np.abs(y[fixed]-x[fixed]))<1.e-6
        rec=dict(frame=i,volume=None if open_shell else vol,
            volume_error=None if open_shell else abs(vol-tet),
            physics_time=now if not open_shell else (event+(i-event)*slow)/24.,
            gauge=s[2] if i else quota/v0-520.,eye_volume=s[1],eye_boost=s[3],
            trapped_pv=isolated,detached_edges=(cut<=state[1]).sum(),
            rms_speed=np.sqrt(np.mean(norms(vel.numpy())**2)),
            gas_pv=state[0],peak=y[:,2].max(),weight_z=w[0],gap=gap,tip_stretch=tipstretch,
            max_stretch=strain[cut>state[1]].max(),floor_fraction=np.mean(y[:,2]<.01))
        records.append({k:None if val is None else float(val) for k,val in rec.items()})
        states.append(y)
        if i%12==0:print(records[-1],flush=True)
    np.savez(out/'states.npz',x=np.stack(states),t=t.astype('i'),cut=removal,event=event,
             weight=np.array([s['weight_z'] for s in records]),nx=nx,ny=ny,
             time=np.array([s['physics_time'] for s in records]),fixed=fixed,
             edges=e,rest=rest,split=cut,masses=masses)
    meta=dict(scene=scene,seed=113,frames=144,fps=24,substeps=sub,dt=dt,K=K,drag=drag,
        atmospheric_pressure=520,dead_volume=dead,mass=wm,flow_scale=pump,threshold=failure,
        rupture=event,seal=seal_frame,recoil_rate=slow,
        max_closed_volume_error=max(r['volume_error'] or 0. for r in records),
        min_contact_gap=min(r['gap'] for r in records),vertices=len(x),faces=len(t),warp=wp.__version__,device=str(wp.get_device()),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['effective units','no membrane self-collision','single-phase gas with reduced bulk modulus',
                     ['approximate crank displacement and aperture seal','instant venting and prescribed crack directions',
                      'vertical weight guide and fixed package backing'][sid]],
        trace=records)
    (out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))

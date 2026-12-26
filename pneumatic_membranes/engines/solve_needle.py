"""Needle-driven failure of a pressurized elastomer. CUDA Warp with saved states."""
from pathlib import Path
import sys, json, os, hashlib
import numpy as np
import warp as wp

V=wp.vec3
A=wp.array

@wp.kernel
def clear(stats:A(dtype=float),gas:A(dtype=float),ctrl:A(dtype=float),h:float):
    gas[0]+=h*ctrl[0]
    gas[1]+=h
    gas[2]+=h*ctrl[1]
    for k in range(4):
        stats[k]=0.

@wp.kernel
def geometry(x:A(dtype=V),tri:A(dtype=wp.vec3i),area:A(dtype=V),stats:A(dtype=float)):
    i=wp.tid()
    t=tri[i]
    p=x[t[0]]
    q=x[t[1]]
    r=x[t[2]]
    n=wp.cross(q-p,r-p)/6.0
    area[i]=n
    wp.atomic_add(stats,0,n[2]*(p[2]+q[2]+r[2]))

@wp.kernel
def pressure(stats:A(dtype=float),gas:A(dtype=float)):
    dp=wp.clamp(gas[0]/wp.max(.1,stats[0])-520.0,-100.0,200.0)
    if gas[1]>=0.0:
        dp=gas[3]*wp.exp(-gas[1]*gas[1]/.0016)
    stats[1]=dp

@wp.kernel
def load(tri:A(dtype=wp.vec3i),area:A(dtype=V),f:A(dtype=V),stats:A(dtype=float),
         gas:A(dtype=float),opening:A(dtype=float)):
    i=wp.tid()
    t=tri[i]
    if gas[1]<opening[i]:
        val=area[i]*stats[1]
        wp.atomic_add(f,t[0],val)
        wp.atomic_add(f,t[1],val)
        wp.atomic_add(f,t[2],val)

@wp.kernel
def springs(x:A(dtype=V),u:A(dtype=V),f:A(dtype=V),edges:A(dtype=wp.vec2i),rest:A(dtype=float),
            stiffness:float,split:A(dtype=float),gas:A(dtype=float)):
    i=wp.tid()
    if gas[1]<split[i]:
        a=edges[i][0]
        b=edges[i][1]
        d=x[b]-x[a]
        n=wp.normalize(d)
        dl=wp.length(d)-rest[i]
        force=stiffness*dl
        if dl<0.0:
            force*=0.34
        val=n*(force+0.017*wp.dot(u[b]-u[a],n))
        wp.atomic_add(f,a,val)
        wp.atomic_sub(f,b,val)

@wp.func
def bucket(a:int,b:int,c:int):
    return ((a*23857)^(b*15131)^(c*28429))&131071

@wp.kernel
def insert(x:A(dtype=V),counts:A(dtype=int),ids:A(dtype=int)):
    i=wp.tid()
    q=x[i]*50.0
    h=bucket(int(wp.floor(q[0])),int(wp.floor(q[1])),int(wp.floor(q[2])))
    k=wp.atomic_add(counts,h,1)
    if k<48:
        ids[48*h+k]=i

@wp.kernel
def repel(x:A(dtype=V),u:A(dtype=V),ref:A(dtype=V),counts:A(dtype=int),ids:A(dtype=int),f:A(dtype=V)):
    i=wp.tid()
    q=x[i]*50.0
    a=int(wp.floor(q[0]))
    b=int(wp.floor(q[1]))
    c=int(wp.floor(q[2]))
    result=V(0.0,0.0,0.0)
    for cell in range(27):
        h=bucket(a+cell%3-1,b+(cell/3)%3-1,c+cell/9-1)
        for k in range(wp.min(counts[h],48)):
            j=ids[48*h+k]
            d=x[i]-x[j]
            r=wp.length(d)
            if r<0.017 and r>0.00001 and wp.length(ref[i]-ref[j])>0.050:
                n=d/r
                result+=n*((0.017-r)*72.0-0.022*wp.min(0.0,wp.dot(u[i]-u[j],n)))
    f[i]+=result

@wp.kernel
def advance(x:A(dtype=V),u:A(dtype=V),f:A(dtype=V),mass:A(dtype=float),h:float,
            gas:A(dtype=float),stats:A(dtype=float),ctrl:A(dtype=float),origin:V,axis:V):
    i=wp.tid()
    m=mass[i]
    if m>0.0:
        g=0.68
        drag=3.55
        if gas[1]>=0.0:
            # Effective flotation diminishes as the sealed gas escapes.
            g=0.68+7.3*(1.0-wp.exp(-gas[1]*22.0))
            drag=1.95+wp.length(u[i])*0.32
        v=(u[i]+(f[i]/m-V(0.0,0.0,g))*h)/(1.0+h*drag)
        p=x[i]+h*v
        if ctrl[2]>0.0:
            tip=origin+axis*gas[2]
            q=p-tip
            along=wp.dot(q,axis)
            radial=q-along*axis
            radius=wp.length(radial)
            # The point spreads its normal load over one material sample.
            if along>0.0 and radius<0.036 and along<0.15:
                impulse=wp.max(0.0,wp.dot(v,axis)-ctrl[1])
                p=p-axis*along
                v=v-axis*impulse
                wp.atomic_add(stats,2,m*impulse/h)
                wp.atomic_add(stats,3,1.0)
        if p[2]<0.009:
            p=V(p[0],p[1],0.009)
            v=V(v[0]*.97,v[1]*.97,wp.max(0.0,v[2]))
        x[i]=p
        u[i]=v
    f[i]=V(0.0,0.0,0.0)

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

def norms(p): return np.linalg.norm(p,axis=-1)
def smooth(t):
    r=np.clip(t,0.,1.)
    return r*r*(3.-2.*r)
def volume(p,tri):
    a,b,c=p[tri].transpose(1,0,2)
    vol=np.cross(b-a,c-a)[:,2]*(a[:,2]+b[:,2]+c[:,2])/6.
    return vol.sum()

def crack(unit,e,t,site):
    """Two unequal running cracks and a shorter side branch in the material domain."""
    ax=unit[site]
    h=np.cross(ax,[0.,0.,1.])
    h/=norms(h)
    j=np.cross(ax,h)
    u,v,z=unit@h,unit@j,unit@ax
    arc=np.arccos(np.clip(z,-1.,1.))
    phase=np.arctan2(v,u)+.37+.23*np.sin(2.3*arc)+.064*np.sin(8.*arc+2.*v)
    phase+=.029*np.sin(22.*u+7.*v)
    phase=(phase+np.pi)%(2*np.pi)-np.pi
    sector=np.searchsorted([-.68,.68],phase)
    def front(mesh):
        th=phase[mesh]
        d=arc[mesh].mean(1)
        seam=np.ptp(sector[mesh],axis=1)>0
        back=np.ptp(th,axis=1)>np.pi
        short=(th.mean(1)<0)&~back
        rate=np.where(back,.052,np.where(short,.071,.043))
        broken=seam&(~short|(d<1.21))
        return np.where(broken,d*rate,100.).astype('f')
    schedule=front(e)
    # Face opens with its first severed link. This shares one clock with mechanics.
    order=np.argsort(e[:,0]*len(unit)+e[:,1])
    key=e[order,0]*len(unit)+e[order,1]
    pairs=np.sort(t[:,[[0,1],[1,2],[0,2]]],axis=2)
    ids=np.searchsorted(key,pairs[:,:,0]*len(unit)+pairs[:,:,1])
    return schedule,schedule[order[ids]].min(1)

def main(scene,out):
    assert scene=='balloon'
    wp.init()
    wp.set_device('cuda:0')
    sub=80
    dt=1/(24*sub)
    stiffness=21.*float(os.getenv('K_SCALE','1.0'))
    unit,t=ico()
    x=unit*.548+[0.,0.,.566]
    e=np.unique(np.sort(t[:,[[0,1],[1,2],[0,2]]],2).reshape(-1,2),axis=0)
    fixed=unit[:,2]<-.986
    ref=unit*.49
    rest=norms(ref[e[:,0]]-ref[e[:,1]])
    a,b,c=ref[t].transpose(1,0,2)
    masses=np.zeros(len(x))
    for j in range(3):np.add.at(masses,t[:,j],norms(np.cross(b-a,c-a))/6)
    masses[fixed]=0.
    assert dt*np.sqrt(stiffness/masses[masses>0].min())<.45
    def dev(q,dtype=float):return wp.array(q,dtype=dtype,device='cuda:0')
    pos,tri,edges=dev(x,V),dev(t,wp.vec3i),dev(e,wp.vec2i)
    m,r,material=dev(masses),dev(rest),dev(ref,V)
    vel=wp.zeros_like(pos)
    f=wp.zeros_like(pos)
    area=wp.zeros(len(t),dtype=V)
    stat=wp.zeros(4)
    ctrl=wp.zeros(3)
    quota=volume(x,t)*535.
    speed0=2.63
    gas=dev([quota,-100.,speed0,0.])
    origin=np.array([0.,0.,1.015])
    axis=np.array([.938,-.205,.285])
    axis/=norms(axis)
    root,direction=V(*origin.tolist()),V(*axis.tolist())
    cut=np.full(len(e),100.,dtype='f')
    removal=np.full(len(t),100.,dtype='f')
    split=dev(cut)
    opening=dev(removal)
    counts=wp.zeros(131072,dtype=int)
    ids=wp.empty(131072*48,dtype=int)
    def run(kernel,n,*args):wp.launch(kernel,dim=n,inputs=list(args),device='cuda:0')
    def step(h,ruptured):
        run(clear,1,stat,gas,ctrl,h)
        run(geometry,len(t),pos,tri,area,stat)
        run(pressure,1,stat,gas)
        run(load,len(t),tri,area,f,stat,gas,opening)
        run(springs,len(e),pos,vel,f,edges,r,stiffness,split,gas)
        if ruptured:
            counts.zero_()
            run(insert,len(pos),pos,counts,ids)
            run(repel,len(pos),pos,vel,material,counts,ids,f)
        run(advance,len(pos),pos,vel,f,m,h,gas,stat,ctrl,root,direction)
    wp.load_module(device='cuda:0')
    def graph(rate,ruptured):
        wp.capture_begin(device='cuda:0')
        for _ in range(8):step(dt*rate,ruptured)
        return wp.capture_end(device='cuda:0')
    full=graph(1.,False)
    fast=graph(.284,True)
    fall=graph(.72,True)
    target=quota
    records=[]
    states=[]
    tips=[]
    event=-1
    contact=-1
    site=-1
    clock=0.
    enabled=os.getenv('NO_PIN','0')!='1'
    failure=float(os.getenv('RUPTURE_STRETCH','2.82'))
    pump=float(os.getenv('FLOW_SCALE','1.0'))
    state=np.array([quota,-100.,speed0,0.])
    for i in range(144):
        if i:
            old=target
            target=quota*(1.+6.72*pump*smooth((i-4.)/55.))
            rate=1.
            graph_now=full
            z=speed0
            if enabled and event<0:
                # Two-stage slide with a gentle final approach.
                z=speed0-1.42*smooth((i-59)/26.)-.54*smooth((i-79)/34.)
            elif event>=0:
                age=i-event
                z=at_break-.032*smooth(age/3.)+1.87*smooth((age-4.)/26.)
                rate=.284 if age<=22 else .72
                graph_now=fast if age<=22 else fall
            step_time=rate/24.
            clock+=step_time
            ctrl.assign(np.array([(target-old)/step_time if event<0 else 0.,(z-state[2])/step_time,float(enabled)],'f'))
            for _ in range(sub//8):wp.capture_launch(graph_now)
        y=pos.numpy()
        s=stat.numpy()
        state=gas.numpy()
        assert np.isfinite(y).all() and np.max(np.abs(y))<8.
        strain=norms(y[e[:,0]]-y[e[:,1]])/rest
        tip=origin+axis*state[2]
        tips.append(tip)
        rel=y-tip
        along=rel@axis
        radial=norms(rel-along[:,None]*axis)
        closest=along[radial<.036].max(initial=-8.)
        dent=0.
        tipstretch=0.
        ids_near=np.flatnonzero((radial<.036)&(np.abs(along)<.002))
        if len(ids_near) and event<0 and s[3]>0.:
            if contact<0:
                contact=i
                seat=state[2]
            local=np.flatnonzero(np.isin(e,ids_near).any(1))
            edge=e[local[strain[local].argmax()]]
            tipstretch=strain[local].max()
            ringmask=(radial>.17)&(radial<.23)&(along>-.35)
            dent=np.median(along[ringmask]) if ringmask.any() else 0.
            if tipstretch>=failure and dent>.054 and s[2]>.05:
                event=i
                site=int(edge[norms(rel[edge]).argmin()])
                at_break=state[2]
                cut,removal=crack(unit,e,t,site)
                split.assign(cut)
                opening.assign(removal)
                gas.assign(np.array([0.,0.,state[2],s[1]],'f'))
                print('puncture',event,site,tipstretch,dent,flush=True)
        opened=event>=0 and i>event
        vol=volume(y,t)
        a,b,c=y[t].astype('d').transpose(1,0,2)
        tet=(a*np.cross(b,c)).sum()/6.
        if not opened:assert vol>0. and abs(vol-tet)<1.e-4
        assert np.max(np.abs(y[fixed]-x[fixed]))<1.e-6
        rec=dict(frame=i,physics_time=clock,volume=None if opened else vol,
            volume_error=None if opened else abs(vol-tet),
            gauge=s[1] if i else 15.,gas_pv=state[0],detached_edges=(cut<=state[1]).sum(),
            rms_speed=np.sqrt(np.mean(norms(vel.numpy())**2)),peak=y[:,2].max(),
            pin_depth=state[2],gap=-closest,tip_stretch=tipstretch,reaction=s[2],indent=dent,
            max_stretch=strain[cut>state[1]].max(),floor_fraction=np.mean(y[:,2]<.011),
            xmin=y[:,0].min(),xmax=y[:,0].max(),ymin=y[:,1].min(),ymax=y[:,1].max())
        records.append({k:None if val is None else float(val) for k,val in rec.items()})
        states.append(y)
        if i%12==0 or i==event:print(records[-1],flush=True)
    np.savez(out/'states.npz',x=np.stack(states),t=t.astype('i'),cut=removal,event=event,
             tip=np.stack(tips),axis=axis,enabled=enabled,site=site,
             time=np.array([s['physics_time'] for s in records]),fixed=fixed,
             edges=e,rest=rest,split=cut,masses=masses)
    meta=dict(scene=scene,seed=113,frames=144,fps=24,substeps=sub,dt=dt,K=stiffness,
        atmospheric_pressure=520,flow_scale=pump,threshold=failure,needle=enabled,
        rupture=event,site=site,first_contact=contact,
        max_closed_volume_error=max(r['volume_error'] or 0. for r in records),
        vertices=len(x),faces=len(t),warp=wp.__version__,device=str(wp.get_device()),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['effective units','sampled point repulsion','regularized finite point contact',
                     'effective pressure relaxation after breach','prescribed material crack paths'],
        trace=records)
    (out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False))

if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))

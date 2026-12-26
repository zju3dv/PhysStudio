"""Finite separation adhesive interfaces on a dynamic PBD sheet. mm, s."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import warp as wp

wp.init()
wp.set_device("cuda:0")
wp.config.enable_backward=False

@wp.kernel
def drift(x:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),old:wp.array(dtype=wp.vec3),
          rest:wp.array(dtype=wp.vec3),mass:wp.array(dtype=float),ctl:wp.array(dtype=wp.vec3),
          h:float,g:wp.vec3):
    i=wp.tid()
    old[i]=x[i]
    if mass[i]>0.:
        x[i]+=v[i]*h*(1.-h*19.)+g*h*h
    else:
        d=rest[i]-rest[0]
        a=ctl[1][0]
        b=ctl[1][1]
        x[i]=ctl[0]+wp.vec3(d[0]*wp.cos(a)-d[1]*wp.sin(b)*wp.sin(a),d[1]*wp.cos(b),-d[0]*wp.sin(a)-d[1]*wp.sin(b)*wp.cos(a))

@wp.kernel
def length_rule(x:wp.array(dtype=wp.vec3),m:wp.array(dtype=float),
                edge:wp.array(dtype=wp.vec2i),L:wp.array(dtype=float),k:float):
    e=wp.tid()
    i=edge[e][0]
    j=edge[e][1]
    d=x[i]-x[j]
    dp=wp.normalize(d)*(k*(wp.length(d)-L[e])/wp.max(1.,m[i]+m[j]))
    x[i]-=m[i]*dp
    x[j]+=m[j]*dp

@wp.kernel
def curvature(x:wp.array(dtype=wp.vec3),m:wp.array(dtype=float),
              tri:wp.array(dtype=wp.vec3i),curl:wp.array(dtype=float),k:float):
    e=wp.tid()
    i=tri[e][0]
    j=tri[e][1]
    l=tri[e][2]
    d=x[i]-2.*x[j]+x[l]
    if curl[e]!=0.:
        t=x[l]-x[i]
        d-=curl[e]*wp.normalize(wp.vec3(-t[2],0.,t[0]))
    dp=d*(k/wp.max(1.,m[i]+4.*m[j]+m[l]))
    x[i]-=m[i]*dp
    x[j]+=2.*m[j]*dp
    x[l]-=m[l]*dp

@wp.func
def radial(p:wp.vec3):
    return wp.vec3(p[0],0.,p[2])

@wp.kernel
def surface(x:wp.array(dtype=wp.vec3),m:wp.array(dtype=float),kind:int,
            ctl:wp.array(dtype=wp.vec3),target:wp.array(dtype=wp.vec3),
            bond:wp.array(dtype=int),weak:wp.array(dtype=float),peak:wp.array(dtype=float),
            damage:wp.array(dtype=float),press:wp.array(dtype=float),tack:float):
    i=wp.tid()
    p=x[i]
    if m[i]>0.:
        a=ctl[0]
        c=ctl[1]
        b=bond[i]
        # b=1 fixed support, b=2 outer winding, b=0 free, b=-1 spent.
        if b>0:
            t=target[i]
            n=wp.vec3(0.,0.,1.)
            if b==2:
                u=t[0]+c[1]
                n=wp.vec3(-wp.sin(u),0.,wp.cos(u))
                t=wp.vec3(c[0],t[1],c[2])+47.*n
            elif kind==2:
                n=wp.normalize(radial(t))
            d=p-t
            opening=wp.max(0.,wp.dot(d,n))
            s=d-n*wp.dot(d,n)
            ratio=wp.sqrt(opening*opening+0.17*wp.dot(s,s))/weak[i]
            peak[i]=wp.max(peak[i],ratio)
            # Bilinear cohesive traction with irreversible unloading stiffness.
            r=peak[i]
            if r>1.:
                damage[i]=wp.min(1.,1.5*(r-1.)/r)
            if damage[i]>=1.:
                if b==2:
                    bond[i]=0
                else:
                    bond[i]=-1
            else:
                p-=wp.min(0.85,tack)*(1.-damage[i])*(opening*n+0.6*s)
        if kind==1:
            d=radial(p-c)
            p+=wp.max(0.,47.-wp.length(d))*wp.normalize(d)
        load=float(0.)
        if kind>0:
            d=radial(p-a)
            load=wp.max(0.,a[1]-wp.length(d))
            p+=load*wp.normalize(d)
            press[i]+=load
        gap=p[2]
        n=wp.vec3(0.,0.,1.)
        if kind==2:
            n=wp.normalize(radial(p))
            gap=wp.length(radial(p))-41.
        p-=wp.min(gap,0.)*n
        # Pressure-sensitive capture requires simultaneous support proximity
        # and nip load. A released roll site can rebond to cardboard once.
        if kind>0 and bond[i]==0 and gap<0.055 and load>0.0001 and tack>0.:
            bond[i]=1
            target[i]=p-wp.max(0.,gap)*n
            peak[i]=0.
            damage[i]=0.
        x[i]=p

@wp.kernel
def velocity(x:wp.array(dtype=wp.vec3),old:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),h:float):
    i=wp.tid()
    v[i]=(x[i]-old[i])/h

def smooth(t):
    s=min(1.,max(t,0.))
    return s*s*(3-2*s)

def drive(scene,t):
    u=.28*t+.72*smooth(t)
    if scene=='protector':
        return [[-71+116*u**1.44,-32+17*u,2.4+156*u**1.13],
                [1.03*smooth(1.8*u)+.31,.21*(1-u)+.04,0]]
    if scene=='tape':
        travel=218*u
        return [[-113+travel,13,12.83],[-17+travel,.992*travel/47,63]]
    theta=np.deg2rad(-44+116*u)
    return [[54.78*np.sin(theta),14,54.78*np.cos(theta)],[theta,0,0]]

def init(scene):
    M,N,L,W={'protector':(45,21,142,64),'tape':(115,13,368,40),'label':(47,33,118,82)}[scene]
    U,V=np.meshgrid(np.linspace(0,L,M),np.linspace(-W/2,W/2,N),indexing='ij')
    q=np.zeros_like(U)
    m=np.ones_like(U)
    b=np.zeros_like(U,dtype='i')
    if scene=='protector':
        x=U-71
        z=q.copy()
        m[(U<3.4)&(V<-28)]=0
        b[U+V+32>11]=1
        strength=.148
    elif scene=='tape':
        phi=np.arctan2(50,96)+np.arcsin(60/np.hypot(50,96))
        line=np.sqrt(50**2+96**2-60**2)
        a=np.clip((U-22)/13,0,phi)
        l=np.clip(U-22-13*phi,0,line)
        x=-113+np.minimum(U-22,0)+13*np.sin(a)+l*np.cos(phi)
        z=13*(1-np.cos(a))+l*np.sin(phi)
        b[U<=22]=1
        turn=U-22-13*phi-line
        on=turn>=0
        angle=phi-turn/47
        x[on]=-17-47*np.sin(angle[on])
        z[on]=63+47*np.cos(angle[on])
        b[on]=2
        strength=np.where(on,.207,.46)
    else:
        theta=np.deg2rad(-76)+U/41
        a=np.minimum(theta,np.deg2rad(-37))
        tail=41*(theta-a)
        x=41*np.sin(a)+tail*np.cos(a)
        z=41*np.cos(a)-tail*np.sin(a)
        b[tail==0]=1
        strength=.36-.29*np.exp(-((U-95)/13)**2-((V-36)/12)**2)
    P=np.stack((x,V,z),-1)
    target=P.copy()
    if scene=='tape':
        target[:,:,0][on]=angle[on]
    return P,target,m,b,U,V,strength

def solve(args,out):
    scene=args.scene
    mode=['protector','tape','label'].index(scene)
    seed=821
    rng=np.random.default_rng(seed)
    P,T,m,b,u,v,strength=init(scene)
    M,N=u.shape
    count=M*N
    du,dv=u[1,0]-u[0,0],v[0,1]-v[0,0]
    def vec(a):return wp.array(a.reshape(-1,3).astype('f'),dtype=wp.vec3)
    def scalar(a):return wp.array(np.ravel(a).astype('f'),dtype=float)
    x,rest,target=vec(P),vec(P),vec(T)
    old=wp.empty_like(x)
    vel=wp.zeros_like(x)
    mass=scalar(m)
    bonds=wp.array(b.ravel(),dtype=int)
    weak=scalar(strength*(1+.08*np.sin(.35*u+.13*v)+rng.normal(0,.032,u.shape))*args.strength)
    damage,peak,press=[wp.zeros(count,dtype=float) for _ in range(3)]
    ctl=vec(np.array(drive(scene,0)))
    # Disjoint colored sets avoid atomic races within any projection.
    I,J=np.indices(u.shape)
    bars=[]
    bends=[]
    swelling=np.zeros_like(u)
    if mode==2:
        swelling=.061*np.exp(-((u-87)/15)**2-((v-32)/13)**2)
    for di,dj in [(1,0),(0,1),(1,1),(1,-1)]:
        valid=(I+di<M)&(J+dj<N)&(J+dj>=0)
        along=I if di else J
        for parity in range(2):
            sel=valid&(along%2==parity)
            start=(I*N+J)[sel]
            edges=np.column_stack((start,start+di*N+dj)).astype('i')
            lengths=np.hypot(di*du,dj*dv)*(1+swelling[sel])
            bars.append((wp.array(edges,dtype=wp.vec2i),scalar(lengths),.86 if di*dj==0 else .47))
        if di*dj==0:
            valid=(I+2*di<M)&(J+2*dj<N)
            for parity in range(3):
                sel=valid&(along%3==parity)
                j=(I*N+J)[sel]+di*N+dj
                tri=np.column_stack((j-di*N-dj,j,j+di*N+dj)).astype('i')
                curl=np.zeros_like(j,dtype=float)
                if mode==2 and di:
                    curl=.27*np.exp(-((u[sel]-110)/8)**2)*(.6+.4*np.sin(v[sel]*.12))
                bends.append((wp.array(tri,dtype=wp.vec3i),scalar(curl)))
    sub,it=[34,36,72][mode],18
    h=1/(24*sub)
    g=wp.vec3(0.,-9810.,0.) if mode==2 else wp.vec3(0.,0.,-9810.)
    bend=[.47,.19,.44][mode]*args.bend
    tack=[.14,.18,.21][mode]*args.tack
    wp.load_module(device="cuda:0")
    with wp.ScopedCapture() as capture:
        wp.launch(drift,count,inputs=[x,vel,old,rest,mass,ctl,h,g])
        for iteration in range(it):
            for e,mem in bends:wp.launch(curvature,len(e),inputs=[x,mass,e,mem,bend])
            for e,L,k in bars:wp.launch(length_rule,len(e),inputs=[x,mass,e,L,k])
            wp.launch(surface,count,inputs=[x,mass,mode,ctl,target,bonds,weak,peak,damage,press,tack])
        wp.launch(velocity,count,inputs=[x,old,vel,h])
    data={k:[] for k in ['xyz','bond','damage','pressure','drive','front']}
    for f in range(-4,144):
        press.zero_()
        for k in range(sub):
            driver=np.array(drive(scene,max(0,(f-1+(k+1)/sub)/143)),dtype='f')
            ctl.assign(driver)
            wp.capture_launch(capture.graph)
        if f<0:continue
        p=x.numpy().reshape(P.shape)
        attached=bonds.numpy().reshape(M,N)
        # Mark edge transitions in material space, including multiple fronts.
        front=np.zeros_like(attached)
        for axis in [0,1]:
            a=np.diff(attached.clip(0,2),axis=axis)!=0
            front+=np.pad(a,[(0,int(axis==0)),(0,int(axis==1))])
        for key,item in zip(data,[p,attached,damage.numpy().reshape(M,N),press.numpy().reshape(M,N),driver,front]):
            data[key].append(item.copy())
        assert np.isfinite(p).all() and np.max(np.abs(p))<500
        if f%12==0 or f==143:
            print(f,(attached==1).sum(),(attached==2).sum(),p.min((0,1)).round(1),p.max((0,1)).round(1),flush=True)
    np.savez(out/'states.npz',**data,u=u,v=v,threshold=weak.numpy().reshape(M,N))
    weights=np.ones_like(u)*du*dv
    weights[[0,-1],:]*=.5
    weights[:,[0,-1]]*=.5
    states=np.array(data['bond'])
    p=np.array(data['xyz'])
    strain=np.concatenate([(np.linalg.norm(np.diff(p,axis=a),axis=-1)/pitch-1).ravel() for a,pitch in [(1,du),(2,dv)]])
    sep=np.hypot(p[...,0],p[...,2])-41 if mode==2 else p[...,2]
    info=dict(scene=scene,seed=seed,backend='Warp cuda:0',warp=wp.__version__,fps=24,frames=144,
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),grid=[M,N],substeps=sub,
              sweeps=it,bending=bend,tack=tack,strength_scale=args.strength,rest_area_mm2=weights.sum(),
              gravity_mm_s2=list(g),min_support_gap_mm=float(sep.min()),max_gap_mm=float(sep.max()),
              max_abs_strain=float(np.abs(strain).max()),abs_strain_p99=float(np.percentile(abs(strain),99)),
              stuck_mm2=((states==1)*weights).sum((1,2)).tolist(),
              roll_mm2=((states==2)*weights).sum((1,2)).tolist(),
              front_samples=(np.array(data['front'])>0).sum((1,2)).tolist(),
              limitations='Discrete PBD, effective compliance, rigid tools, no film self-collision or calibrated peel force. Roll radius held constant.')
    (out/'metrics.json').write_text(json.dumps(info,indent=2))
    assert sep.min()>-.01
    if args.strength==args.bend==args.tack==1:
        delta=info['stuck_mm2'][-1]-info['stuck_mm2'][0]
        assert (delta if mode else -delta)>.22*weights.sum(),delta
        if mode==1:
            roll=info['roll_mm2']
            assert roll[0]>8200 and roll[0]-roll[-1]>6000 and roll[-1]>100
            assert min(np.diff(roll))>-900
        if mode==2:assert p[...,1].min()>-67

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('scene',choices=['protector','tape','label'])
    ap.add_argument('output',type=Path)
    for key in ['strength','bend','tack']:ap.add_argument('--'+key,type=float,default=1.)
    args=ap.parse_args()
    assert args.strength>0 and 0<=args.bend<=2 and args.tack>=0
    args.output.mkdir(exist_ok=True,parents=True)
    solve(args,args.output)

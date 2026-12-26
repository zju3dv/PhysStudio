"""Three-dimensional APIC deposition and axisymmetric impact experiments."""
from pathlib import Path
import math,sys,json,time,hashlib
import numpy as np
import warp as wp
wp.set_module_options({'enable_backward':False})
GPU='cuda:0'
PI=math.pi
FPS=24
N=144

def smooth(t,a,b):
    x=min(1.,max(0.,(t-a)/(b-a)))
    return x*x*(3.-2.*x)

def travel(t,a,b,edge=.16):
    x=max(0.,min(b-a,t-a))
    if x<edge:
        return .5*x*x/(edge*(b-a-edge))
    if x>b-a-edge:
        return 1.-.5*(b-a-x)**2/(edge*(b-a-edge))
    return (x-edge*.5)/(b-a-edge)

def pose(t,sauce):
    if sauce:
        a=travel(t,.44,2.44)
        b=travel(t,3.19,5.26)
        x=-31.+62.*(a-b)
        y=-13.+26.*smooth(t,2.67,3.03)+8.45*math.sin(3.8*PI*(a+b))
        z=10.5+11.*(1.-smooth(t,0.,.34))+7.*(smooth(t,2.41,2.78)-smooth(t,2.89,3.18))+17.*smooth(t,5.23,5.93)
        d=2.46*travel(t,.19,2.38)+2.51*travel(t,2.94,5.19)-.16*smooth(t,2.39,2.57)-1.3*smooth(t,5.19,5.81)
    else:
        u=travel(t,1.17,4.56,.36)
        x=-8.50+18.05*u-4.05*smooth(t,4.35,5.22)-1.7*smooth(t,5.18,5.95)
        y=.38*math.sin(1.45*PI*u)
        z=4.96+7.05*(1.-smooth(t,0.,.59))+.27*u+3.32*smooth(t,4.38,5.18)+10.35*smooth(t,5.07,5.94)
        d=2.01*travel(t,.20,4.85,.72)-.57*smooth(t,4.86,5.37)
    return x,y,z,d

@wp.func
def flow(p:float,r:float,l:float,ty:float,k:float,n:float):
    a=float(0.)
    for i in range(24):
        u=(float(i)+.5)*r/24.
        a+=u*u*wp.pow(wp.max(0.,p*u/(2.*l)-ty)/k,1./n)
    return a*3.14159265*r/24.

@wp.kernel
def feed(track:wp.array(dtype=wp.vec4),path:wp.array2d(dtype=float),count:int,dt:float,
         R:float,b:float,e:float,r:float,l:float,ty:float,k:float,n:float,C:float):
    # Invert compliance + fully developed Herschel-Bulkley outlet hydraulics.
    V=float(0.)
    for j in range(1,count):
        d=track[j][3]
        S=3.14159265*(.55*R*d*(b+e)+.45*d*d*(b+.75*e))
        lo=float(0.)
        hi=wp.max(0.,(S-V)/C)
        for it in range(15):
            p=.5*(lo+hi)
            if C*p+V+dt*flow(p,r,l,ty,k,n)>S:
                hi=p
            else:
                lo=p
        q=flow(lo,r,l,ty,k,n)
        V+=q*dt
        path[j,0]=V
        path[j,1]=q
        path[j,2]=lo
        path[j,3]=S
        path[j,4]=wp.pow(wp.max(0.,lo*r/(2.*l)-ty)/k,1./n)

@wp.struct
class Material:
    x:wp.array(dtype=wp.vec3)
    v:wp.array(dtype=wp.vec3)
    affine:wp.array(dtype=wp.mat33)
    tau:wp.array(dtype=wp.mat33)
    pressure:wp.array(dtype=float)
    plastic:wp.array(dtype=float)
    damage:wp.array(dtype=float)
    structure:wp.array(dtype=float)
    strain:wp.array(dtype=float)
    trace:wp.array(dtype=float)
    outlet:wp.array(dtype=wp.vec3)
    path:wp.array2d(dtype=float)
    track:wp.array(dtype=wp.vec4)
    gm:wp.array3d(dtype=float)
    gp:wp.array3d(dtype=wp.vec3)
    log:wp.array(dtype=float)
    tick:wp.array(dtype=int)
    dt:float
    dx:float
    vol:float
    rho:float
    G:float
    B:float
    K:float
    n:float
    Y:float
    r:float
    offset:wp.vec3
    sauce:int

@wp.func
def nozzle(a:Material,t:int):
    b=a.track[t]
    return wp.vec3(b[0],b[1],b[2])

@wp.func
def basepos(g:wp.vec3):
    return wp.vec3(wp.floor(g[0]-.5),wp.floor(g[1]-.5),wp.floor(g[2]-.5))

@wp.func
def w(x:float):
    return wp.vec3(.5*(1.5-x)*(1.5-x),.75-(x-1.)*(x-1.),.5*(x-.5)*(x-.5))

@wp.func
def wet_radius(a:Material,t:int):
    # Receding wet core at the exit. Capillary stress, yield and
    # extensional resistance give a characteristic minimum draw velocity.
    wet=a.r
    if a.sauce==0:
        q=a.path[t,1]
        vdraw=17.5
        wet=wp.min(a.r,wp.sqrt(q/(3.14159265*vdraw)+.43*.43))
    return wet

@wp.func
def exit_speed(a:Material,t:int,r:float,wet:float):
    avg=a.path[t,1]/(3.14159265*wet*wet)
    speed=avg
    if a.sauce==0:
        # Blunted profile, normalized by its area integral.
        m=1.+1./a.n
        speed*=1.+.30*(2./m-(1.+2./m)*wp.pow(wp.min(1.,r/wet),m))
    return speed

@wp.kernel
def p2g(a:Material):
    p=wp.tid()
    t=a.tick[0]
    if (float(p)+.5)*a.vol>a.path[t,0]:
        return
    if (float(p)+.5)*a.vol>a.path[t-1,0]:
        o=a.outlet[p%a.outlet.shape[0]]
        a.trace[p]=o[2]
        a.structure[p]=1.
        wet=wet_radius(a,t)
        xy=wp.vec3(o[0],o[1],0.)*(wet/a.r)
        a.x[p]=nozzle(a,t)+xy
        a.v[p]=(nozzle(a,t)-nozzle(a,t-1))/a.dt-wp.vec3(0.,0.,exit_speed(a,t,wp.length(xy),wet))
    g=(a.x[p]-a.offset)/a.dx
    b=basepos(g)
    f=g-b
    wx=w(f[0])
    wy=w(f[1])
    wz=w(f[2])
    stress=a.tau[p]-a.pressure[p]*wp.identity(n=3,dtype=float)
    A=.992*a.affine[p]-(4.*a.dt/(a.rho*a.dx*a.dx))*stress
    for i in range(3):
        for j in range(3):
            for k in range(3):
                X=int(b[0])+i
                Y=int(b[1])+j
                Z=int(b[2])+k
                weight=wx[i]*wy[j]*wz[k]
                d=(wp.vec3(float(i),float(j),float(k))-f)*a.dx
                wp.atomic_add(a.gm,X,Y,Z,weight)
                wp.atomic_add(a.gp,X,Y,Z,weight*(a.v[p]+A*d))

@wp.kernel
def grid(a:Material):
    i,j,k=wp.tid()
    m=a.gm[i,j,k]
    if m<1.e-8:
        a.gp[i,j,k]=wp.vec3(0.)
        return
    t=a.tick[0]
    pt=wp.vec3(float(i),float(j),float(k))*a.dx+a.offset
    v=a.gp[i,j,k]/m-wp.vec3(0.,0.,9810.*a.dt)
    # Stationary wetting support, partial slip at the upper boundary layer.
    if pt[2]<.06*a.dx:
        if v[2]<0.:
            wp.atomic_add(a.log,0,-v[2]*m*a.rho*a.vol)
        v=wp.vec3(0.,0.,wp.max(0.,v[2])*.12)
    elif a.sauce==0 and pt[2]<1.1*a.dx:
        v=wp.vec3(.92*v[0],.92*v[1],v[2])
    rel=pt-nozzle(a,t)
    rs=wp.sqrt(rel[0]*rel[0]+rel[1]*rel[1])
    if rs<a.r*1.48 and rel[2]>=-.31*a.dx:
        u=(nozzle(a,t)-nozzle(a,t-1))/a.dt
        wet=wet_radius(a,t)
        if rs<wet+.25*a.dx:
            # Finite neck adhesion. An upward pull can only transfer a
            # bounded tensile traction to the liquid across the opening.
            target=u[2]-exit_speed(a,t,rs,wet)
            cap=wp.max(2.65*a.Y,98.)*a.dt/(a.rho*a.dx)
            if a.sauce==0 and rs<.82*wet:
                cap*=5.
            v=wp.vec3(u[0],u[1],wp.min(target,v[2]+cap))
        else:
            v=wp.vec3(v[0],v[1],wp.min(u[2],v[2]))
    a.gp[i,j,k]=v

@wp.kernel
def g2p(a:Material):
    p=wp.tid()
    t=a.tick[0]
    if (float(p)+.5)*a.vol>a.path[t,0]:
        return
    g=(a.x[p]-a.offset)/a.dx
    b=basepos(g)
    f=g-b
    wx=w(f[0])
    wy=w(f[1])
    wz=w(f[2])
    L=wp.mat33(0.)
    v=wp.vec3(0.)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                u=a.gp[int(b[0])+i,int(b[1])+j,int(b[2])+k]
                d=wp.vec3(float(i),float(j),float(k))-f
                val=(wx[i]*wy[j]*wz[k])*u
                v+=val
                L+=wp.outer(val,d)
    L=L*(4./a.dx)
    I=wp.identity(n=3,dtype=float)
    div=L[0,0]+L[1,1]+L[2,2]
    D=.5*(L+wp.transpose(L))-div/3.*I
    W=.5*(L-wp.transpose(L))
    # Objective rate, J2 equivalent shear, implicit HB plastic multiplier.
    S=a.tau[p]
    trial=S+a.dt*(W*S-S*W+2.*a.G*D)
    q=wp.sqrt(wp.max(.5*wp.ddot(trial,trial),1.e-12))
    rate=wp.sqrt(wp.max(2.*wp.ddot(D,D),0.))
    # Kinetic structure model. Strain disrupts the paste network. It
    # reforms slowly at rest; the high-shear neck yields most readily.
    lam=a.structure[p]
    if a.sauce==0:
        lam=(lam+a.dt/.38)/(1.+a.dt*(1./.38+1.12*rate))
        a.structure[p]=lam
    yield_local=a.Y*(.29+.71*lam)
    consistency=a.K*(.73+.27*lam)
    if q>yield_local:
        dr=q-yield_local
        gamma=wp.min(dr/(a.dt*a.G),wp.pow(dr/consistency,1./a.n))
        for it in range(5):
            y=consistency*wp.pow(wp.max(gamma,1.e-10),a.n)
            gamma=wp.max(0.,gamma-(a.dt*a.G*gamma+y-dr)/(a.dt*a.G+a.n*y/wp.max(gamma,1.e-10)))
        trial*=wp.max(0.,1.-a.dt*a.G*gamma/q)
        a.plastic[p]+=gamma*a.dt
    # Cavitation in the locally stretched outlet neck; accumulated opening
    # increases free-volume compliance until the two surfaces part.
    tip=nozzle(a,t)
    gap=tip[2]-a.x[p][2]
    if gap<1.8*a.r and gap>.59*a.dx and a.x[p][2]>1.3*a.dx:
        a.damage[p]=wp.min(1.,a.damage[p]+a.dt*wp.max(0.,L[2,2]-2.)*.88)
    tensile=(1.-.97*a.damage[p])*wp.max(2.0*yield_local,44.)
    a.pressure[p]=wp.clamp(a.pressure[p]-a.dt*a.B*div,-tensile,.75*a.B)
    if a.sauce==0 and a.damage[p]>.45 and trial[2,2]>0.:
        trial*=wp.max(0.,1.-a.dt*75.*a.damage[p])
    if a.damage[p]>.83 and trial[2,2]>0.:
        trial*=wp.max(0.,1.-a.dt*230.)
    a.strain[p]=rate
    a.tau[p]=trial
    a.affine[p]=L
    # A fully damaged, dilute free fragment cannot carry residual shear
    # across an empty stencil. Relax its traction with the cavitation law.
    if a.sauce==0 and a.damage[p]>.96:
        a.tau[p]=.74*a.tau[p]
        a.pressure[p]=wp.max(0.,a.pressure[p])
    if wp.length(v)>850.:
        wp.atomic_add(a.log,1,1.)
        v=wp.normalize(v)*850.
    # The trailing film wets the bore. Resolve adhesive transport at
    # subcell distances instead of snapping contact when a node changes.
    if a.sauce==0 and gap<.74*a.dx and gap>-.5*a.dx:
        rtip=wp.length(wp.vec3(a.x[p][0]-tip[0],a.x[p][1]-tip[1],0.))
        tool=(tip-nozzle(a,t-1))/a.dt
        wet=wet_radius(a,t)
        if rtip<.84*wet and tool[2]>0.:
            entrain=wp.clamp((.74*a.dx-gap)/(.39*a.dx),0.,1.)*wp.clamp(tool[2]*.2,0.,1.)
            feedvel=tool-wp.vec3(0.,0.,exit_speed(a,t,rtip,wet))
            v+=entrain*(feedvel-v)
    x=a.x[p]+a.dt*v
    if x[2]<.145*a.dx:
        x=wp.vec3(x[0],x[1],.145*a.dx)
        v=wp.vec3(v[0]*.5,v[1]*.5,wp.max(v[2],0.))
    # Hard guard only outside the physical working region; count every hit.
    r=(x-a.offset)/a.dx
    high=wp.vec3(float(a.gm.shape[0]-3),float(a.gm.shape[1]-3),float(a.gm.shape[2]-3))
    if r[0]<2. or r[1]<2. or r[2]<2. or r[0]>high[0] or r[1]>high[1] or r[2]>high[2]:
        wp.atomic_add(a.log,2,1.)
        x=a.offset+a.dx*wp.vec3(wp.clamp(r[0],2.,high[0]),wp.clamp(r[1],2.,high[1]),wp.clamp(r[2],2.,high[2]))
        v=wp.vec3(0.)
    a.v[p]=v
    a.x[p]=x

@wp.kernel
def advance(a:Material):
    a.tick[0]+=1

@wp.kernel
def splat(a:Material,field:wp.array3d(dtype=float),dye:wp.array3d(dtype=float),ds:float):
    p=wp.tid()
    pos=(a.x[p]-a.offset)/ds
    spread=.69*a.dx/ds
    reach=int(wp.ceil(3.*spread))
    scale=a.vol/(15.74961*wp.pow(spread*ds,3.))
    for i in range(-reach,reach+1):
        for j in range(-reach,reach+1):
            for k in range(-reach,reach+1):
                x=int(pos[0])+i
                y=int(pos[1])+j
                z=int(pos[2])+k
                d=(wp.vec3(float(x),float(y),float(z))-pos)/spread
                q=wp.dot(d,d)
                if q<9. and x>=0 and y>=0 and z>=0 and x<field.shape[0] and y<field.shape[1] and z<field.shape[2]:
                    val=scale*wp.exp(-.5*q)
                    wp.atomic_add(field,x,y,z,val)
                    wp.atomic_add(dye,x,y,z,val*a.trace[p])

@wp.kernel
def shade(points:wp.array(dtype=wp.vec3),field:wp.array3d(dtype=float),dye:wp.array3d(dtype=float),color:wp.array(dtype=float)):
    p=wp.tid()
    v=points[p]
    base=wp.vec3(wp.floor(v[0]),wp.floor(v[1]),wp.floor(v[2]))
    u=v-base
    num=float(0.)
    den=float(0.)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                wt=(1.-wp.abs(u[0]-float(i)))*(1.-wp.abs(u[1]-float(j)))*(1.-wp.abs(u[2]-float(k)))
                num+=wt*dye[int(base[0])+i,int(base[1])+j,int(base[2])+k]
                den+=wt*field[int(base[0])+i,int(base[1])+j,int(base[2])+k]
    color[p]=wp.clamp(num/wp.max(den,.0001),0.,1.)

def run(fn,n,*args):
    wp.launch(fn,dim=n,inputs=list(args),device=GPU)

def zeros(n,t=float):
    return wp.zeros(n,dtype=t,device=GPU)

@wp.kernel
def histogram(field:wp.array3d(dtype=float),hist:wp.array(dtype=int)):
    i,j,k=wp.tid()
    value=field[i,j,k]
    if value>.05:
        wp.atomic_add(hist,wp.min(1023,int(value*1024.)),1)

def reconstruct(a,field,dye,ds,mc,count,origin,iso):
    if count<1:
        return np.empty((0,3),np.float32),np.empty((0,3),np.int32),np.empty(0,np.float32),0.
    field.zero_()
    dye.zero_()
    run(splat,count,a,field,dye,ds)
    # Approximate an equal-volume implicit surface, damping only the
    # isovalue in time. No remeshing feedback enters the motion.
    hist=zeros(1024,int)
    run(histogram,field.shape,field,hist)
    bins=hist.numpy()
    target=count*a.vol/ds**3
    level=np.interp(target,np.cumsum(bins[::-1]),np.arange(1023,-1,-1)/1024.)
    level=float(np.clip(level-.005,.21,.56))
    if count>300:
        iso[0]+=np.clip(.44*(level-iso[0]),-.028,.028)
    else:
        iso[0]=level
    mc.surface(field,float(iso[0]))
    if mc.verts.shape[0]<1 or mc.indices.shape[0]<3:
        return np.empty((0,3),np.float32),np.empty((0,3),np.int32),np.empty(0,np.float32),0.
    verts=mc.verts.numpy().copy()
    faces=mc.indices.numpy().reshape(-1,3).copy()
    if not len(verts):
        return verts,faces,np.empty(0,np.float32),0.
    color=zeros(len(verts))
    run(shade,len(verts),mc.verts,field,dye,color)
    verts=verts*ds+origin
    verts[:,2]=np.maximum(verts[:,2],-.085)
    # Resolve orientation from the enclosed signed volume.
    A,B,C=verts[faces].astype(np.float64).transpose(1,0,2)
    measure=np.einsum('ij,ij->',A,np.cross(B,C))/6.
    if measure<0.:
        faces=faces[:,[0,2,1]].copy()
    return verts,faces,color.numpy().copy(),abs(float(measure))

def dispense(out,sauce):
    started=time.monotonic()
    a=Material()
    a.sauce=int(sauce)
    slowdown=2 if sauce else 3
    steps=192
    a.dt=1./(FPS*slowdown*steps)
    a.dx=1.08 if sauce else .50
    a.r=2.8 if sauce else 2.25
    a.rho=.00113 if sauce else .00131
    a.B=3700. if sauce else 3200.
    a.G=370. if sauce else 490.
    a.K=4.8 if sauce else 7.75
    a.n=.47 if sauce else .44
    a.Y=22. if sauce else 42.
    geom=(20.,21.,7.,a.r,17.) if sauce else (7.,10.,5.,a.r,10.)
    compliance=.126 if sauce else .023
    nt=(N-1)*steps+1
    track=np.asarray([pose(i/(FPS*steps),sauce) for i in range(nt)],np.float32)
    a.track=wp.array(track,dtype=wp.vec4,device=GPU)
    a.path=zeros((nt,5))
    run(feed,1,a.track,a.path,nt,a.dt,*geom,a.Y,a.K,a.n,compliance)
    path=a.path.numpy().copy()
    rng=np.random.default_rng(17)
    spacing=.50*a.dx
    # Equal-volume inlets, dephased across each cross section.
    disk=[]
    cap=int(np.ceil(a.r/spacing))
    for i in range(-cap,cap+1):
        for j in range(-cap,cap+1):
            x,y=i*spacing,j*spacing
            if x*x+y*y<a.r*a.r:
                dye=0. if sauce else max(math.exp(-((x+1.29)**2+(abs(y)-1.52)**2)/.20),math.exp(-((x-.75)**2+(abs(y)-1.84)**2)/.19))
                disk.append((x,y,dye))
    rng.shuffle(disk)
    a.outlet=wp.array(np.asarray(disk,np.float32),dtype=wp.vec3,device=GPU)
    a.vol=PI*a.r*a.r*spacing/len(disk)
    capacity=int(math.ceil(float(path[-1,0])/a.vol))+4
    print('inlet',path[-1], 'capacity',capacity, 'peak flow',float(path[:,1].max()),flush=True)
    for name in ('x','v'):
        setattr(a,name,zeros(capacity,wp.vec3))
    for name in ('affine','tau'):
        setattr(a,name,zeros(capacity,wp.mat33))
    for name in ('plastic','damage','strain','pressure','trace','structure'):
        setattr(a,name,zeros(capacity))
    shape=(114,90,38) if sauce else (84,48,52)
    origin=np.array([-shape[0]//2,-shape[1]//2,-5],np.float32)*a.dx
    a.offset=wp.vec3(*origin)
    a.gm=zeros(shape)
    a.gp=zeros(shape,wp.vec3)
    a.log=zeros(3)
    a.tick=zeros(1,int)
    ds=a.dx/(2.8 if sauce else 3.2)
    shape2=tuple(np.ceil(np.array(shape)*a.dx/ds).astype(int).tolist())
    field=zeros(shape2)
    dye=zeros(shape2)
    mc=wp.MarchingCubes(*shape2,max_verts=500000,max_tris=1000000,device=GPU)
    def step():
        a.gm.zero_()
        a.gp.zero_()
        run(advance,1,a)
        run(p2g,capacity,a)
        run(grid,shape,a)
        run(g2p,capacity,a)
    wp.synchronize()
    with wp.ScopedCapture(device=GPU) as capture:
        for _ in range(16):
            step()
    stats=[]
    iso=[.37]
    for f in range(N):
        if f:
            for _ in range(steps//16):
                wp.capture_launch(capture.graph)
        j=f*steps
        count=int(path[j,0]/a.vol+.5)
        pos=a.x.numpy()[:count].copy()
        vel=a.v.numpy()[:count].copy()
        plastic=a.plastic.numpy()[:count].copy()
        pres=a.pressure.numpy()[:count].copy()
        shear=a.strain.numpy()[:count].copy()
        damage=a.damage.numpy()[:count].copy()
        assert np.isfinite(pos).all() and np.isfinite(vel).all(),f
        verts,faces,colors,mesh_vol=reconstruct(a,field,dye,ds,mc,count,origin,iso)
        log=a.log.numpy().copy()
        if count:
            below=pos[:,2]<a.dx
            r=np.linalg.norm(pos[:,:2]-track[j,:2],axis=1)
            in_neck=(r<1.5*a.r)&(pos[:,2]>track[j,2]-1.25*a.dx)
            footprint=np.ptp(pos[below,:2],axis=0) if np.any(below) else np.zeros(2)
            speed=float(np.linalg.norm(vel,axis=1).max())
            height=float(pos[:,2].max())
            near=float(in_neck.sum())
            contact=float(below.sum())
            plastic_mean=float(plastic.mean())
            max_shear=float(shear.max())
        else:
            footprint=np.zeros(2)
            near=contact=speed=height=plastic_mean=max_shear=0.
        row=list(map(float,path[j]))+[count,count*a.vol,contact,near,height,mesh_vol,speed,plastic_mean,max_shear,*map(float,footprint),*map(float,log),float(iso[0])]
        stats.append(row)
        np.savez(out/f'{f:04d}.npz',time=j*a.dt,pose=track[j],r=a.r,verts=verts,faces=faces,dye=colors,
                 x=pos,v=vel,pressure=pres,plastic=plastic,shear=shear,damage=damage,structure=a.structure.numpy()[:count],pigment=a.trace.numpy()[:count],
                 state=path[j],particle_volume=a.vol,iso=iso[0])
        if f%12==0 or f==143:
            print('frame',f,'secs',round(time.monotonic()-started,1),'data',np.round(row,3).tolist(),flush=True)
    return dict(dt=a.dt,substeps=steps,slowdown=slowdown,dx=a.dx,shape=shape,volume_per_particle=a.vol,structure_kinetics=(None if sauce else dict(recovery_s=.38,breakdown_per_strain=1.12,yield_floor=.29,K_floor=.73)),
                material=dict(G=a.G,bulk=a.B,yield_Pa=a.Y,K=a.K,n=a.n,density_g_per_mm3=a.rho),
                chamber=dict(geometry=list(geom),compliance=compliance,opening_Pa=2.*geom[4]*a.Y/a.r),
                columns='volume_mm3 Q_mm3_s gauge_Pa squeeze_mm3 wall_shear_per_s count material_volume_mm3 wet_count lip_count max_z_mm mesh_volume_mm3 peak_speed_mm_s mean_plastic max_shear_per_s foot_x_mm foot_y_mm base_impulse_uNs speed_limits boundary_hits isovalue'.split(),
                samples=stats,limitations='Reduced vented chamber, regularized finite bulk modulus, flat bed, grid-limited neck rupture. Mesh volume is separate from particle mass.')

if __name__=='__main__':
    scene,folder=sys.argv[1:]
    out=Path(folder)
    assert scene in ('paste','ketchup','oobleck')
    wp.config.kernel_cache_dir=str(out/'warp_cache')
    wp.init()
    wp.set_device(GPU)
    assert wp.get_device(GPU).is_cuda
    if scene=='oobleck':
        from impact import impact
        result=impact(out)
    else:
        result=dispense(out,scene=='ketchup')
    result.update(scene=scene,seed=17,fps=FPS,frames=N,device=GPU,warp=wp.__version__,
                  sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if p.name in ('solve.py','impact.py')})
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))

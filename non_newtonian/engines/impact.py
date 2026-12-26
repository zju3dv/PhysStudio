"""Force-coupled guided indentation over an annular dispersive gravity wave."""
import numpy as np
import warp as wp
import math
GPU='cuda:0'
wp.set_module_options({'enable_backward':False})

@wp.struct
class Bath:
    state:wp.array2d(dtype=float)
    stress:wp.array3d(dtype=float)
    friction:wp.array3d(dtype=float)
    loads:wp.array2d(dtype=float)
    wave:wp.array2d(dtype=float)
    pressure:wp.array2d(dtype=float)
    u:wp.array2d(dtype=float)
    next_u:wp.array2d(dtype=float)
    joint:wp.array2d(dtype=float)
    dt:float
    tick:wp.array(dtype=int)

@wp.kernel
def squeeze_flow(b:Bath):
    i,j,k=wp.tid()
    z=b.state[i,0]
    v=b.state[i,1]
    touch=wp.clamp((z+.12)/.48,0.,1.)
    gap=wp.max(5.,39.-wp.max(z,0.))
    # Cylindrical quadrature of the incompressible squeeze-flow mode.
    r=.5*(float(j)+.5)
    w=(float(k)+.5)/16.
    e=6.*w*(1.-w)
    radial=3.*r*(1.-2.*w)/gap
    shape=wp.sqrt(3.*e*e+radial*radial)
    gamma=v*touch*shape/gap
    # Frictional network grows rapidly and relaxes more slowly.
    a=wp.max(0.,gamma)/17.
    power=a*a*a*a
    target=power/(1.+power)
    if i==2:
        target=0.
    t=.027
    if target>b.friction[i,j,k]:
        t=.00135
    f=(b.friction[i,j,k]+target*b.dt/t)/(1.+b.dt/t)
    b.friction[i,j,k]=f
    decay=.0008+.032*f
    s=(b.stress[i,j,k]+b.dt*88500.*f*gamma)/(1.+b.dt/decay)
    s=wp.max(0.,s)*touch
    b.stress[i,j,k]=s
    tau=s+4.4*gamma+24.*wp.tanh(gamma/2.)
    da=3.14159265*r/16.
    wp.atomic_add(b.loads,i,0,tau*da*shape*touch*.000001)
    wp.atomic_add(b.loads,i,1,wp.abs(gamma)*da/1017.876)
    wp.atomic_add(b.loads,i,2,f*da/1017.876)
    wp.atomic_add(b.loads,i,3,s*da*shape/1017.876)

@wp.func
def ease(x:float):
    t=wp.clamp(x,0.,1.)
    return t*t*(3.-2.*t)

@wp.kernel
def drive(b:Bath):
    i=wp.tid()
    t=float(b.tick[0]+1)*b.dt
    z=b.state[i,0]
    v=b.state[i,1]
    goal=-8.+35.*(ease((t-.01)/.97)-ease((t-1.04)/.53))
    actuator=.145*(goal-z)-.006*v
    if i>0:
        cycle=t-.49*wp.floor(t/.49)
        actuator=1.5696
        if cycle<.076 or cycle>.249:
            actuator=.31*(-40.-z)-.013*v
    # Net free-surface back pressure and network load.
    depth=wp.max(z,0.)
    load=b.loads[i,0]+.001017876*12.32*wp.max(0.,depth+b.wave[i,0])*wp.clamp((z+.1)*3.,0.,1.)
    v+=6250.*b.dt*(actuator-load)
    zn=z+b.dt*v
    if zn>33.:
        zn=33.
        v=wp.min(0.,v)
    b.state[i,0]=zn
    b.state[i,1]=v
    b.state[i,2]=b.loads[i,3]
    b.state[i,3]=wp.max(load,b.state[i,3])
    b.state[i,4]=wp.max(zn,b.state[i,4])
    b.state[i,5]=load
    b.state[i,6]=b.loads[i,1]
    b.state[i,7]=b.loads[i,2]
    b.state[i,8]=9.*(wp.max(0.,zn)-depth)/b.dt
    b.state[i,9]=actuator

@wp.kernel
def surface_pressure(b:Bath):
    i,j=wp.tid()
    r=18.25+.5*float(j)
    h=b.wave[i,j]
    right=b.wave[i,wp.min(j+1,59)]-h
    left=h-b.wave[i,wp.max(j-1,0)]
    curvature=4.*((r+.25)*right/wp.sqrt(1.+4.*right*right)-(r-.25)*left/wp.sqrt(1.+4.*left*left))/r
    b.pressure[i,j]=9810.*h-21800.*curvature
    # Stress transmission into the annulus strengthens in high shear.
    shear=wp.abs(b.u[i,j+1]-b.u[i,j])*2.
    ratio=shear/56.
    target=wp.max(b.state[i,7]*wp.exp(-(r-18.)/7.),ratio*ratio/(1.+ratio*ratio))
    if i==2:
        target=0.
    b.joint[i,j]+=(target-b.joint[i,j])*(b.dt/.006)

@wp.kernel
def momentum(b:Bath):
    i,j=wp.tid()
    if j==0:
        b.next_u[i,j]=b.state[i,8]/(30.+b.wave[i,0])
        return
    v=b.u[i,j]
    # Harmonic wall damping and radial dissipation in the wetted annulus.
    jam=.5*(b.joint[i,j-1]+b.joint[i,j])
    visc=154.+355.*jam
    lap=4.*(b.u[i,j+1]-2.*v+b.u[i,j-1])
    grad=2.*(b.pressure[i,j]-b.pressure[i,j-1])
    b.next_u[i,j]=(v+b.dt*(visc*lap-grad))/(1.+b.dt*(23.+42.*jam))

@wp.func
def radial_flux(b:Bath,i:int,j:int):
    if j==0:
        return 18.*b.state[i,8]
    if j==60:
        return 0.
    vel=b.next_u[i,j]
    up=b.wave[i,j]
    if vel>0.:
        up=b.wave[i,j-1]
    return (18.+.5*float(j))*vel*(30.+up)

@wp.kernel
def mass_flux(b:Bath,out:wp.array2d(dtype=float)):
    i,j=wp.tid()
    out[i,j]=b.wave[i,j]+b.dt*(radial_flux(b,i,j)-radial_flux(b,i,j+1))/(.5*(18.25+.5*float(j)))

@wp.kernel
def commit(b:Bath,h:wp.array2d(dtype=float)):
    i,j=wp.tid()
    b.wave[i,j]=h[i,j]
    b.u[i,j]=b.next_u[i,j]
    if i==0 and j==0:
        b.tick[0]+=1

def impact(out):
    b=Bath()
    def zeros(dims):
        return wp.zeros(dims,dtype=float,device=GPU)
    a=np.zeros((3,10),np.float32)
    a[:,0]=[-8.,-40.,-40.]
    b.state=wp.array(a,dtype=float,device=GPU)
    b.stress=zeros((3,36,16))
    b.friction=zeros((3,36,16))
    b.loads=zeros((3,4))
    b.wave=zeros((3,60))
    b.pressure=zeros((3,60))
    b.u=zeros((3,61))
    b.next_u=zeros((3,61))
    b.joint=zeros((3,60))
    b.tick=wp.zeros(1,dtype=int,device=GPU)
    h=zeros((3,60))
    steps=384
    dt=1./(96*steps)
    b.dt=dt
    def step():
        b.loads.zero_()
        for kernel,dims,args in [(squeeze_flow,(3,36,16),[b]),(drive,3,[b]),(surface_pressure,(3,60),[b]),
                                (momentum,(3,60),[b]),(mass_flux,(3,60),[b,h]),(commit,(3,60),[b,h])]:
            wp.launch(kernel,dim=dims,inputs=args,device=GPU)
    block=8
    with wp.ScopedCapture(device=GPU) as capture:
        for _ in range(block):
            step()
    ticks=np.arange(143*steps//block+1)
    time=ticks*dt*block
    weight=np.ones_like(time)
    for t0 in [.173,.663,1.153]:
        weight+=5.8*np.exp(-.5*((time-t0)/.0065)**2)
    clock=np.cumsum(weight)-weight[0]
    frames=np.rint(np.interp(np.linspace(0.,clock[-1],144),clock,ticks)).astype(int)
    snapshots=[]
    err=[]
    elevations=[]
    last=0
    radius=np.r_[0.,8.,15.,17.82,18.05,18.25+.5*np.arange(60),47.97]
    for frame,tick in enumerate(frames):
        for _ in range(tick-last):
            wp.capture_launch(capture.graph)
        last=tick
        A=b.state.numpy().copy()
        H=b.wave.numpy().copy()
        J=b.joint.numpy().copy()
        assert np.isfinite(A).all() and np.isfinite(H).all(),frame
        error=np.max(abs(H@(18.25+.5*np.arange(60))-324.*np.maximum(0.,A[:,0])))*math.pi
        err.append(float(error))
        elevations.append(np.column_stack([H.max(axis=1),H.min(axis=1),H[:,-1]]).tolist())
        snapshots.append(A.tolist())
        Z=np.empty((3,len(radius)))
        jam=np.empty_like(Z)
        for lane in range(3):
            edge=H[lane,0]
            z=A[lane,0]
            # Reconstruction of the contact line hidden just inside the ram.
            under=min(-z-.055,edge)
            Z[lane,:5]=[under,under,under,under,edge]
            Z[lane,5:-1]=H[lane]
            Z[lane,-1]=H[lane,-1]
            Z[lane]+=1.04*np.exp(-(48.-radius)/.94)
            Z[lane]+=np.clip(z+edge+.1,0.,1.)*.53*np.exp(-np.abs(radius-18.)/.74)
            jam[lane,:4]=A[lane,7]
            jam[lane,4:]=np.r_[J[lane,0],J[lane],J[lane,-1]]
        np.savez(out/f'{frame:04d}.npz',time=time[tick],state=A,h=H,u=b.u.numpy(),surface_r=radius,
                 surface_z=Z,jam=jam,stress=b.stress.numpy(),friction=b.friction.numpy())
        if frame%12==0 or frame==143:
            print(frame,'depth',A[:,0],'peaks',A[:,3],'wave',H.min(),H.max(),'err',error,flush=True)
    return dict(dt=dt,mean_slow_motion=4,sample_time_s=time[frames].tolist(),samples=snapshots,
                columns='depth_mm velocity_mm_s normal_Pa peak_force_N peak_depth_mm force_N shear_per_s frictional_fraction flux_mm2_s actuator_N'.split(),
                heights=elevations,height_columns=['peak','trough','outer_wall'],max_volume_error_mm3=max(err),
                peak_force_N=A[:,3].tolist(),peak_depth_mm=A[:,4].tolist(),
                lanes=['slow','impact','impact_no_frictional_network'],
                limitations='Mode-reduced under-ram squeeze flow with rate-activated Maxwell stress, axisymmetric free-surface waves, no entrained air or splashing. Control clipped at 33 mm.')

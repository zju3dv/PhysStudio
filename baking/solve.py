"""Thin-column baking, in mm and degrees Celsius. CUDA only."""
from pathlib import Path
import os, sys, json, hashlib, time
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import warp as wp

HERE = Path(__file__).resolve().parent
SCENES = ('bread', 'cookie', 'pancake')
NR, NA = 216, 896
DEV = 'cuda:0'
wp.set_module_options({'enable_backward': False})


@wp.func
def ramp(x:float):
    y = wp.clamp(x, 0.0, 1.0)
    return y*y*(3.0-2.0*y)


@wp.kernel
def bake(p:wp.array2d(dtype=float), a:wp.array2d(dtype=float), b:wp.array2d(dtype=float),
         kind:int, na:int, n:int, heat:float, gas:float, creep:float, fracture:float, dt:float):
    i = wp.tid()
    k = i%na
    l = i-k+(k+na-1)%na
    r = i-k+(k+1)%na
    u = wp.min(i+na,n-na+k)
    d = wp.max(i-na,k)
    T = a[i,0]
    B = a[i,1]
    W = a[i,2]
    S = a[i,3]
    G = a[i,4]
    A = a[i,5]
    stress = a[i,6]
    D = a[i,7]
    color = a[i,8]
    edge = p[i,3]
    h = p[i,2]*(1.0+G)*wp.exp(-A)
    env = 23.0+heat*205.0
    base = 23.0+heat*87.0
    top = 2.7
    contact = 3.25
    loss = 61.0
    evap = 4.5
    mix = 1.35
    if kind == 1:
        env = 23.0+heat*173.0
        top = 2.65
        contact = 3.6
        loss = 37.0
        evap = 4.3
        mix = 1.0
    if kind == 2:
        env = 23.0
        base = 23.0+heat*113.0
        top = 0.44
        contact = 2.35
        loss = 26.0
        evap = 2.6
        mix = 5.5
    factor = p[i,4]*(1.0+0.36*edge)
    e = W*evap*ramp((T-72.0)/44.0)*factor
    lap = a[l,0]+a[r,0]+a[u,0]+a[d,0]-4.0*T
    diffusion = a[l,2]+a[r,2]+a[u,2]+a[d,2]-4.0*W
    B += dt*(contact*factor*(base-B)+0.4*(T-B))
    T += dt*(top*factor*(env-T)+mix*(B-T)-loss*e+14.0*lap)
    W = wp.clamp(W+dt*(8.0*diffusion-e),0.0,1.0)
    setrate = 5.2*ramp((0.72*B+0.28*T-68.0)/30.0)
    S += dt*setrate*(1.0-S)
    # Reduced gas pressure relaxation with arrest by gelatinization.
    demand = ramp((B-32.0)/61.0)
    target = 0.95*demand*p[i,5]
    if kind == 1:
        target = 0.28*demand*p[i,5]
    if kind == 2:
        target = 0.40*demand*p[i,5]
    dg = 5.4*(gas*target-G)*(1.0-S)*(0.70+0.30*W)
    if kind == 1:
        dg -= G*1.5*D*(1.0-S)
    G = wp.max(0.0,G+dt*dg)
    # Extensional Bingham squeeze: driving pressure proportional to depth.
    melt = ramp((B-28.0)/21.0)*(0.56+0.44*W)
    rate = 0.26*dg
    if kind == 1:
        rate = 6.8*melt*wp.max(0.0,h/30.0-0.07-0.44*S)*(1.0-S)
    if kind == 2:
        rate = 0.78*wp.max(0.0,h/6.0-0.57-0.55*S)*(1.0-S)
    smooth = a[l,5]+a[r,5]+a[u,5]+a[d,5]-4.0*A
    A += dt*(creep*rate+36.0*smooth)
    # Maxwell tension, skin contraction, local damage and crack-tip assistance.
    stiffness = 0.22+0.78*ramp((T-55.0)/47.0)
    load = stiffness*(0.65*rate*creep+0.68*dg+0.21*e)
    stress = wp.max(0.0,stress+dt*(load-(4.1-3.7*stiffness+4.0*D)*stress))
    near = wp.max(wp.max(a[l,7],a[r,7]),wp.max(a[u,7],a[d,7]))
    if kind != 2:
        excess = stress+0.095*near-p[i,7]
        D += dt*fracture*24.0*wp.max(0.0,excess)*(1.0-D)
    browning = wp.max(0.0,T-99.0)/41.0
    if kind == 2:
        browning = wp.max(0.0,B-83.0)/36.0*(0.39+edge)
    color += dt*(1.0-color)*3.3*browning*(1.0-W)
    b[i,0] = T
    b[i,1] = B
    b[i,2] = W
    b[i,3] = S
    b[i,4] = G
    b[i,5] = A
    b[i,6] = stress
    b[i,7] = D
    b[i,8] = color


@wp.kernel
def integrate_area(a:wp.array2d(dtype=float), scale:wp.array(dtype=float), na:int, nr:int):
    k = wp.tid()
    integral = float(0.0)
    for j in range(nr):
        i = j*na+k
        integral += (2.0*float(j)+1.0)*wp.exp(a[i,5])
        scale[i] = wp.sqrt(integral)/(float(j)+1.0)


@wp.kernel
def bubbles(nuc:wp.array2d(dtype=float), state:wp.array2d(dtype=float),
            a:wp.array2d(dtype=float), gas:float, dt:float):
    j = wp.tid()
    i = int(nuc[j,0])
    S = a[i,3]
    B = a[i,1]
    V = state[j,0]
    burst = state[j,1]
    hole = state[j,2]
    if burst < 0.5:
        V += dt*gas*nuc[j,1]*ramp((B-nuc[j,2])/26.0)*(1.0-0.79*S)
        if V > 1.0+0.45*S:
            burst = 1.0
    else:
        V *= wp.exp(-dt*119.0)
        hole += dt*(85.0*(1.0-hole)*ramp(V*6.0)-4.0*(1.0-S)*hole)
    state[j,0] = V
    state[j,1] = burst
    state[j,2] = hole


@wp.kernel
def skin(p:wp.array2d(dtype=float), a:wp.array2d(dtype=float),
         scale:wp.array(dtype=float), state:wp.array2d(dtype=float),
         mesh:wp.array2d(dtype=float), kind:int):
    i = wp.tid()
    G = a[i,4]
    S = a[i,3]
    D = a[i,7]
    W = a[i,2]
    H = p[i,2]*(1.0+G-0.045*(1.0-W))*wp.exp(-a[i,5])
    x = p[i,0]*scale[i]
    y = p[i,1]*scale[i]
    q = p[i,6]
    opening = float(0.0)
    lip = float(0.0)
    z = H
    if kind == 0:
        # q is signed transverse distance to a finite curved blade incision.
        width = 1.5+16.9*D*G*p[i,9]
        t = wp.abs(q)/width
        opening = (1.0-ramp((t-0.53)/0.59))*p[i,9]
        lip = wp.exp(-5.5*(t-1.16)*(t-1.16))*D*p[i,9]
        z += (1.8+p[i,8])*G*p[i,10]+lip*(3.52+1.58*wp.tanh(q))
        z += opening*(-3.55+G*(6.2-4.6*t+1.85*p[i,8]))
    if kind == 1:
        width = 0.13+0.54*D
        opening = D*(1.0-ramp((q/width-0.15)/1.15))
        lip = D*wp.exp(-3.2*(q/width-1.48)*(q/width-1.48))
        z += 0.22*lip-(0.85+0.82*S)*opening+(0.098+0.064*S)*p[i,8]
    if kind == 2:
        j = int(p[i,9])
        V = state[j,0]
        hole = state[j,2]
        radius = wp.pow(V+0.000001,0.33333)
        t = q/(0.02+radius)
        cap = wp.max(0.0,1.0-t*t)
        opening = hole*(1.0-ramp((q-0.42)/0.36))
        lip = hole*wp.exp(-19.0*(q-0.84)*(q-0.84))
        z += p[i,10]*(0.79*radius*cap*cap+0.16*lip-0.98*opening)
        z += S*0.065*p[i,8]
    mesh[i,0] = x
    mesh[i,1] = y
    mesh[i,2] = wp.max(0.04,z)
    mesh[i,3] = opening
    mesh[i,4] = lip


def material(kind, rng):
    R = (106., 31., 68.)[kind]
    rr, theta = np.meshgrid(np.arange(1, NR+1)/NR, np.arange(NA)*(2*np.pi/NA), indexing='ij')
    r, t = rr.ravel(), theta.ravel()
    X, Y = r*np.cos(t), r*np.sin(t)
    coords = np.array([X,Y])*490+512

    def noise(s):
        f = gaussian_filter(rng.standard_normal((1024,1024)).astype('f'), s)
        return np.clip(map_coordinates(f, coords, order=1)/f.std(), -2.6, 2.6)

    wide, mid, fine, grit = [noise(s) for s in (64,18,4,1.5)]
    # Homothetic reference rays keep the annular area Jacobian positive.
    rim = 1+np.tile((.018,.021,.022)[kind]*wide[-NA:]+(.005,.007,.004)[kind]*mid[-NA:],NR)
    x, y = R*X*rim, R*Y*rim
    edge = r**7
    fac = 1+.049*wide+.026*mid+.024*fine
    porosity = 1+.038*wide+.012*mid
    w = np.ones_like(x)
    seed = np.zeros((1,4))
    if kind == 0:
        y *= .76
        h = 6+52*(1-r**2)**.55 + .8*wide+.26*mid+.12*fine
        dist = x-.46*y+6*(y/60)**2+.41*fine+.14*grit
        blade = np.clip(np.rint(dist/44),-1,1)
        q = dist-blade*44
        w = np.clip((.88-r)/.18,0,1)*np.sqrt(np.maximum(0.,1-((y+blade*10)/59)**2))
        threshold = .09+.41*(1-w)**2+.5*np.clip((abs(q)-15)/6,0,1)+.012*mid
        feature = np.maximum(0.,fine+.54*grit-1.26)**1.35*.46
    elif kind == 1:
        h = 2.83+26.8*(1-r**2)**.68+.78*wide+.36*mid+.065*fine
        points = rng.uniform(-37,37,(88,2))
        query = np.c_[x+.92*mid+.24*fine+.08*grit,y+.86*noise(17)+.23*noise(4)]
        distances, ids = cKDTree(points).query(query,k=2)
        q = (distances[:,1]**2-distances[:,0]**2)/(2*np.linalg.norm(points[ids[:,0]]-points[ids[:,1]],axis=1))
        threshold = .16+.046*mid+.035*wide+.64*np.clip((q-.46)/.96,0,1)
        feature = np.zeros_like(x)
    else:
        h = 1.1+4.9*(1-r**9)**.44+.13*wide+.048*mid
        threshold = np.ones_like(x)
        centers = []
        for j in range(1100):
            cx,cy = rng.uniform(-64,64,2)
            size = rng.uniform(1.65,3.85) if j<115 else rng.uniform(.52,1.75)
            if cx*cx+cy*cy > (64-size)**2:
                continue
            if any((cx-a)**2+(cy-b)**2 < (size+c+.42)**2 for a,b,c in centers):
                continue
            centers.append((cx,cy,size))
            if len(centers)>=265:
                break
        C = np.asarray(centers)
        dist, index = cKDTree(C[:,:2]).query(np.c_[x,y],k=6)
        relative = dist/C[index,2]
        w = index[np.arange(len(x)),relative.argmin(1)]
        q = relative.min(1)
        feature = C[w,2]
        anchor = cKDTree(np.c_[x,y]).query(C[:,:2])[1]
        seed = np.c_[anchor,rng.uniform(1.95,7.8,len(C)),rng.uniform(30.,86.,len(C)),C[:,2]]
    p = np.c_[x,y,np.maximum(1.,h),edge,fac,porosity,q,np.maximum(.045,threshold),.72*fine+.38*grit,w,feature]
    return np.ascontiguousarray(p,'f'),np.ascontiguousarray(seed,'f')


def run(scene, out):
    start = time.monotonic()
    kind = SCENES.index(scene)
    seed = 68122+kind
    p,nuc = material(kind,np.random.default_rng(seed))
    controls = {k:float(os.environ.get('BAKE_'+k.upper(),1)) for k in ('heat','gas','creep','fracture')}
    assert all(0<=v<=1.2 for v in controls.values())
    assert out.is_absolute() and out.is_dir() and not (out/'0000.npz').exists()
    wp.init()
    wp.set_device(DEV)
    assert wp.get_device().is_cuda
    n = len(p)
    initial = np.zeros((n,9),'f')
    initial[:,:2] = 23.
    initial[:,2] = 1.
    a = wp.array(initial,dtype=float,device=DEV)
    b = wp.empty_like(a)
    rest = wp.array(p,dtype=float,device=DEV)
    seeds = wp.array(nuc,dtype=float,device=DEV)
    cells = wp.zeros((len(nuc),3),dtype=float,device=DEV)
    mesh = wp.zeros((n,5),dtype=float,device=DEV)
    scale = wp.zeros(n,dtype=float,device=DEV)
    np.savez(out/'reference.npz',p=p,nuc=nuc,grid=[NR,NA],scene=scene,seed=seed)
    sub = 4
    dt = 1./(143*sub)
    stats = []
    params = [kind,NA,n,*controls.values(),dt]
    fields = ['skin_C','bulk_C','water','set','gas','log_area','tension','damage','browning']
    weights = np.repeat(2*np.arange(NR)+1,NA).astype(float)
    ref_r = np.linalg.norm(p[:,:2],axis=1).reshape(NR,NA)
    weights *= np.tile(ref_r[-1]**2,NR)
    weights /= weights.sum()
    for f in range(144):
        if f:
            for step in range(sub):
                wp.launch(bake,n,inputs=[rest,a,b,*params],device=DEV)
                a,b = b,a
                if kind==2:
                    wp.launch(bubbles,len(nuc),inputs=[seeds,cells,a,controls['gas'],dt],device=DEV)
        wp.launch(integrate_area,NA,inputs=[a,scale,NA,NR],device=DEV)
        wp.launch(skin,n,inputs=[rest,a,scale,cells,mesh,kind],device=DEV)
        v,m,c = a.numpy(),mesh.numpy(),cells.numpy()
        assert all(np.isfinite(x).all() for x in (v,m,c))
        assert v.min()>=-1.e-5 and v[:,:2].max()<280 and v[:,[2,3,7,8]].max()<=1.00001
        radii = np.linalg.norm(m[:,:2],axis=1).reshape(NR,NA)
        assert m[:,2].min()>0 and radii[-1].max()<200
        J = float(np.sum(weights*np.exp(v[:,5])))
        area = float(np.sum(radii[-1].astype(float)**2)/np.sum(ref_r[-1].astype(float)**2))
        assert np.diff(radii,axis=0).min()>0 and abs(J-area)<1.e-4
        diag = dict(zip(fields,(np.sum(v.T*weights,axis=1)).tolist()))
        diag.update(frame=f,height_mm=float(m[:,2].max()),width_mm=float(np.ptp(m[:,0])),
                    mean_area_ratio=J,area_closure_error=abs(J-area),opening=float(np.sum(m[:,3]*weights)),
                    max_skin_C=float(v[:,0].max()),ruptures=int(c[:,1].sum()),
                    min_radial_step_mm=float(np.diff(radii,axis=0).min()))
        if f:
            assert diag['set']>=stats[-1]['set']-1.e-6 and diag['ruptures']>=stats[-1]['ruptures']
        stats.append(diag)
        np.savez(out/f'{f:04}.npz',mesh=m,fields=v.astype('f2'),cells=c)
        if f%24==0 or f==143:
            print(diag,flush=True)
    record = dict(scene=scene,seed=seed,frames=144,fps=24,device=DEV,gpu=wp.get_device().name,
                  warp=wp.__version__,numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  grid=[NR,NA],controls=controls,substeps=sub,duration_s=(1500,660,105)[kind],
                  elapsed_s=time.monotonic()-start,fields=fields,bubble_count=len(nuc) if kind==2 else 0,
                  limitations=['Two thermal nodes per column','Reduced extensional flow and cohesive relief',
                               'Effective kinetics, no resolved vapor or explicit internal crumb'],
                  checks=['finite','positive height','no radial inversions','integrated area residual < 1e-4','bounded phases','monotone mean set and burst count'],
                  diagnostics=stats)
    (out/'metrics.json').write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))

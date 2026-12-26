"""Constrained capillary relaxation on a moving axial mesh and a wetting plane."""
import warp as wp
import numpy as np
from series import *

FIELDS = 'pendant bridge site neck first r1 second r2 connected pressure height'.split()
GRAV = 9.81/GAMMA

@wp.func
def height(v:float, r:float):
    # Positive root of h^3 + 3 a^2 h = 6 V / pi.
    u = 3.0*v/PI
    w = wp.pow(u+wp.sqrt(u*u+r*r*r*r*r*r),1.0/3.0)
    return w-r*r/w

@wp.func
def volume(r: wp.array(dtype=float), dz: float, stop: int):
    total = float(0.0)
    for j in range(stop):
        a = r[j]
        b = r[j+1]
        total += a*a+a*b+b*b
    return total*dz*PI/3.0

@wp.kernel
def relax(s: wp.array(dtype=float), r: wp.array(dtype=float), aux: wp.array2d(dtype=float),
          cmd: wp.array2d(dtype=float), start:int, count:int):
    for step in range(count):
        k = start+step
        gap = cmd[k,1]
        dz = gap/float(N-1)
        dv = cmd[k,2]-cmd[k-1,2]
        s[0] += dv
        s[10] = height(s[0],LIP)
        # A deposition is nucleated when the hanging cap first intersects the plane.
        if s[1]==0.0 and s[2]<2.0 and s[10]>=gap and dv>0.0:
            s[1] = 1.0
            R = (gap*gap+LIP*LIP)/(2.0*gap)
            for j in range(N):
                h = float(j)*dz
                r[j] = wp.sqrt(wp.max(0.0,h*(2.0*R-h)))
            r[0] = 0.125
            r[N-1] = LIP

        if s[1]>0.0:
            # Differentiate each conical frustum's area and volume. Gravity
            # uses the cell midpoint. The moving end is pinned at the orifice.
            num = float(0.0)
            den = float(0.0)
            for j in range(N-1):
                a = r[j]
                b = r[j+1]
                z = (float(j)+0.5)*dz
                d = wp.sqrt(dz*dz+(a-b)*(a-b))
                g = (2.0*a+b)*dz/3.0
                e = d+(a+b)*(a-b)/d+GRAV*z*g
                mob = float(1.0)
                if j==0:
                    e -= 2.0*COS*a
                    mob = 0.52
                else:
                    c = r[j-1]
                    l = wp.sqrt(dz*dz+(a-c)*(a-c))
                    gm = (2.0*a+c)*dz/3.0
                    e += l+(a+c)*(a-c)/l+GRAV*(z-dz)*gm
                    g += gm
                aux[j,0] = mob*e
                aux[j,1] = mob*g
                num += mob*e*g
                den += mob*g*g
            rate = 61.0*DT
            deficit = (s[0]-volume(r,dz,N-1))/PI
            pressure = (num+deficit/rate)/den
            s[9] = pressure*GAMMA
            for j in range(N-1):
                r[j] += rate*(pressure*aux[j,1]-aux[j,0])
            # Project the nonlinear residual onto the volume normal.
            correction = (s[0]-volume(r,dz,N-1))/(PI*den)
            for j in range(N-1):
                r[j] += correction*aux[j,1]
            neck = float(LIP)
            cut = int(N-1)
            for j in range(1,N-1):
                if r[j] < neck:
                    neck = r[j]
                    cut = j
            s[3] = neck
            if neck < 0.068:
                idx = 4+2*int(s[2])
                s[idx] = volume(r,dz,cut)
                s[idx+1] = r[0]
                s[0] -= s[idx]
                s[1] = 0.0
                s[2] += 1.0
                s[3] = 0.0
                s[9] = 0.0
                s[10] = height(s[0],LIP)
        if s[8]==0.0:
            for j in range(int(s[2])):
                a = s[5+2*j]
                h = height(s[4+2*j],a)
                # Unbalanced Young force resisted by contact-line friction.
                s[5+2*j] += DT*12.0*(COS-(a*a-h*h)/(a*a+h*h))
            if s[2]==2.0 and s[5]+s[7]>=SEP:
                s[8] = 1.0

def bridge(trace):
    c = np.array([stage(k/SUB) for k in range((FRAMES-1)*SUB+1)],'f')
    cmd = wp.array(c,dtype=float)
    s = wp.zeros(len(FIELDS),dtype=float)
    radius = wp.zeros(N,dtype=float)
    aux = wp.zeros((N,2),dtype=float)
    states,rings = [],[]
    for f in range(FRAMES):
        if f:
            wp.launch(relax,1,[s,radius,aux,cmd,(f-1)*SUB+1,SUB])
        states.append(s.numpy().copy())
        rings.append(radius.numpy().copy())
    a,r = np.array(states),np.array(rings)
    b = a[:,1]>0
    residual = c[::SUB,2]-a[:,0]-a[:,4]-a[:,6]
    geom = PI*c[::SUB,1]/(3*(N-1))*np.sum(r[:,1:]**2+r[:,:-1]**2+r[:,1:]*r[:,:-1],axis=1)
    m = dict(fields=FIELDS,contacts=(np.where(np.diff(b.astype(int))==1)[0]+1).tolist(),
             breaks=(np.where(np.diff(b.astype(int))==-1)[0]+1).tolist(),merged=np.where(a[:,8]>0)[0][:1].tolist(),
             deposited_uL=a[-1,[4,6]].tolist(),residue_uL=float(a[-1,0]),
             volume_error_uL=float(max(abs(residual).max(),abs(geom[b]-a[b,0]).max())))
    fields,err = coalesce(a)
    m['volume_error_uL'] = max(err,m['volume_error_uL'])
    m['peak_height_mm'] = float(fields[-1].max())
    tr = [trace('Tip height above slide','mm',2,c[::SUB,1]),trace('Minimum neck radius','mm',3,a[:,3]),
          trace('Liquid on slide','uL',2,a[:,4]+a[:,6]),
          trace('Merged center height','mm',3,fields[:,GRID//2,GRID//2])]
    return dict(surface=fields,state=a,radii=r,pose=c[::SUB]),m,tr

# Height graph on glass after the two mobile contact lines touch.
K = 13.5
DELTA = 0.066

@wp.kernel
def seed(h: wp.array2d(dtype=float), s: wp.array(dtype=float)):
    i,j = wp.tid()
    x = float(i-GRID//2)*DX
    y = float(j-GRID//2)*DX
    value = float(0.0)
    for k in range(2):
        u = x-(float(k)-0.5)*SEP
        a = s[5+2*k]
        b = height(s[4+2*k],a)
        radius = (a*a+b*b)/(2.0*b)
        value += wp.max(0.0,wp.sqrt(wp.max(0.0,radius*radius-u*u-y*y))+b-radius)
    h[i,j] = value

@wp.func
def normal(h: wp.array2d(dtype=float), i:int,j:int, a:int,b:int):
    d = (h[i+a,j+b]-h[i,j])/DX
    t = (h[i-b,j+a]-h[i+b,j-a]+h[i+a-b,j+b+a]-h[i+a+b,j+b-a])/(4.0*DX)
    return d/wp.sqrt(1.0+d*d+t*t)

@wp.kernel
def pressure_field(h: wp.array2d(dtype=float), p: wp.array2d(dtype=float), acc: wp.array(dtype=float)):
    i,j = wp.tid()
    if i>0 and j>0 and i<GRID-1 and j<GRID-1:
        div = normal(h,i,j,1,0)+normal(h,i,j,-1,0)+normal(h,i,j,0,1)+normal(h,i,j,0,-1)
        value = GRAV*h[i,j]-div/DX+(1.0-COS)/DELTA*wp.exp(-h[i,j]/DELTA)
        p[i,j] = value
        if h[i,j]>0.0:
            wp.atomic_add(acc,0,value)
            wp.atomic_add(acc,1,1.0)

@wp.kernel
def descend(h: wp.array2d(dtype=float), p: wp.array2d(dtype=float), acc: wp.array(dtype=float)):
    i,j = wp.tid()
    if i>0 and j>0 and i<GRID-1 and j<GRID-1:
        v = wp.max(0.0,h[i,j]+K*DT*(acc[0]/acc[1]-p[i,j]))
        h[i,j] = v
        wp.atomic_add(acc,2,v)

@wp.kernel
def project(h: wp.array2d(dtype=float), acc: wp.array(dtype=float), vol:float):
    i,j = wp.tid()
    h[i,j] *= vol/(acc[2]*DX*DX)

def coalesce(a):
    fields = np.zeros((FRAMES,GRID,GRID),'f')
    idx = np.where(a[:,8]>0)[0]
    if not len(idx):
        return fields,0.
    first = idx[0]
    target = float(a[first,4]+a[first,6])
    h,p = [wp.zeros((GRID,GRID),dtype=float) for _ in range(2)]
    acc = wp.zeros(3,dtype=float)
    wp.launch(seed,h.shape,[h,wp.array(a[first],dtype=float)])
    def step():
        acc.zero_()
        wp.launch(pressure_field,h.shape,[h,p,acc])
        wp.launch(descend,h.shape,[h,p,acc])
        wp.launch(project,h.shape,[h,acc,target])
    step()
    graph = wp.get_device().is_cuda
    if graph:
        with wp.ScopedCapture() as capture:
            for j in range(10):
                step()
    for f in idx:
        if f>first:
            if graph:
                for j in range(SUB//10):
                    wp.capture_launch(capture.graph)
            else:
                for j in range(SUB):
                    step()
        fields[f] = h.numpy()
    return fields, float(np.max(abs(fields[idx].sum((1,2))*DX**2-target)))

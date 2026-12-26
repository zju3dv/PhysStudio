"""Warp kernels. Units: mm, g, s, micro-newtons, Pa."""
import math
import os
import warp as wp
from model import (DT, TIP, BORE, TAPER, CAP, CONE, AREA, BOTTOM, MAX_DROPS,
                   N, R, DX, CUP_X, LEVELS, TIP_OUT, BORE_OUT, PLATE_Z,
                   PLATE_HALF, EDGE, WET_ANGLE, SIGMA, SUPPORT_FACTOR)

if os.environ.get("PIPETTE_WARP_CACHE"):
    wp.config.kernel_cache_dir = os.environ["PIPETTE_WARP_CACHE"]

P0 = 101325.
DONOR = (LEVELS[0]-BOTTOM)*AREA
MU_H = 440000.0  # shear modulus times shell thickness
AT = math.pi * TIP**2
AB = math.pi * BORE**2
COS_THETA = math.cos(math.radians(WET_ANGLE))
BENDING = 235000.0
CONTACT = 750000.0
WDT = DT*4.
PI = 3.14159265

@wp.kernel
def clear(s: wp.array(dtype=float)):
    s[0] = 0.0
    s[13] = 0.0
    s[14] = 0.0
    s[15] = 10.0

@wp.kernel
def membrane(x: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.vec3i),
             ref: wp.array(dtype=wp.vec4), force: wp.array(dtype=wp.vec3),
             dv: wp.array(dtype=wp.vec3), s: wp.array(dtype=float)):
    i = wp.tid()
    t = tri[i]
    a = x[t[0]]
    b = x[t[1]]
    c = x[t[2]]
    n = wp.cross(b-a, c-a)
    wp.atomic_add(s, 0, wp.dot(a, n)/6.0)
    # Pressure traction, assembled as a consistent nodal load.
    for j in range(3):
        wp.atomic_add(dv,t[j],n/6.0)
    m = ref[i]
    if m[3] > 0.0:
        u = (b-a)*m[0]
        v = (b-a)*m[1] + (c-a)*m[2]
        uu = wp.dot(u,u)
        vv = wp.dot(v,v)
        uv = wp.dot(u,v)
        J2 = wp.max(uu*vv-uv*uv, 0.01)
        # Incompressible neo-Hookean plane stress with thickness stretch 1/J.
        pu = (u-(vv*u-uv*v)/(J2*J2)) * (MU_H*m[3])
        pv = (v-(uu*v-uv*u)/(J2*J2)) * (MU_H*m[3])
        fb = -(pu*m[0] + pv*m[1])
        fc = -pv*m[2]
        wp.atomic_add(force,t[0],-fb-fc)
        wp.atomic_add(force,t[1],fb)
        wp.atomic_add(force,t[2],fc)
        wp.atomic_max(s,14,wp.sqrt(0.5*(uu+vv+wp.sqrt((uu-vv)*(uu-vv)+4.0*uv*uv))))
        wp.atomic_min(s,15,wp.sqrt(J2))

@wp.kernel
def flexure(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
            adj: wp.array2d(dtype=int), force: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    d = x[i]-rest[i]
    m = adj[i,0]
    for j in range(m):
        k = adj[i,j+1]
        d -= (x[k]-rest[k])/float(m)
    # Gradient of a quadratic discrete curvature energy.
    f = -BENDING*d
    wp.atomic_add(force,i,f)
    for j in range(m):
        wp.atomic_add(force,adj[i,j+1],-f/float(m))

@wp.func
def height(v: float):
    k = (BORE-TIP)/TAPER
    h = TAPER + (v-CONE)/AB
    if v < CONE:
        h = (wp.pow(TIP*TIP*TIP+3.0*k*v/PI,1.0/3.0)-TIP)/k
    return h

@wp.kernel
def hydraulic(s: wp.array(dtype=float), ctrl: wp.array(dtype=wp.vec3),
              tick: wp.array(dtype=int), drops: wp.array2d(dtype=float),
              waves: wp.array3d(dtype=float), impulse: wp.array(dtype=float)):
    it = tick[0]
    p = ctrl[it]
    z = p[1]
    head = BOTTOM+s[7]/AREA+waves[0,N//2,N//2]-z
    wet = p[0] < -CUP_X+R and head > 0.0
    vol = s[0]+CAP-s[2]
    if it == 0:
        s[1] = vol
    press = P0*(s[1]/vol-1.0)
    s[11] = 0.0
    transfer = float(0.0)
    if not wet and s[2] <= 0.0:
        # Open gas path equilibrates rapidly through the empty tip.
        s[16] += s[1]-vol
        s[1] = vol
        press = 0.0
        s[3] = 0.0
        s[11] = 1.0
    else:
        h = height(s[2])
        rad = wp.min(BORE,TIP+(BORE-TIP)*h/TAPER)
        length = wp.min(h,TAPER)
        # Exact integrals of 1/A and 1/A^2 over a linear cone.
        inertia = 0.001*(2.0/AT+length/(PI*TIP*rad)+(h-length)/AB)
        resistance = 8.0*0.012/PI*(2.0/wp.pow(TIP,4.0)+length*(TIP*TIP+TIP*rad+rad*rad)/(3.0*wp.pow(TIP*rad,3.0))+(h-length)/wp.pow(BORE,4.0))
        dp = -press - 9.81*h + 2.0*COS_THETA*SIGMA/rad
        q = s[3]
        if wet:
            dp += 9.81*head
        else:
            # Pinned outlet: no air ingestion through a wetted meniscus.
            r = wp.max(TIP,wp.pow(s[5]*0.2387324,1.0/3.0))
            dp += 2.0*SIGMA/r
        # Backward linearization of gas compression and quadratic entrance loss.
        q = (inertia*q + DT*dp)/(inertia+DT*(resistance+0.0007*wp.abs(q)/(AT*AT)+DT*(P0+press)/vol))
        if not wet:
            q = wp.min(0.0,q)
        transfer = wp.clamp(q*DT,-s[2],CAP-s[2])
        s[3] = transfer/DT
        s[2] += transfer
        if wet:
            s[7] = DONOR-(s[12]+transfer)
            s[12] += transfer
            impulse[0] -= transfer
        else:
            s[5] -= transfer
        press = P0*(s[1]/(vol-transfer)-1.0)
    s[4] = press
    # Drop weight method, with a finite capillary-inertial thinning time.
    weight = 9.81*s[5]
    support = 2.0*PI*TIP_OUT*SIGMA*SUPPORT_FACTOR
    if weight > support:
        s[6] += DT*wp.sqrt(SIGMA/(0.001*TIP_OUT*TIP_OUT*TIP_OUT))*wp.sqrt(weight/support-1.0)
    if s[6] >= 1.0 and s[9] < float(MAX_DROPS):
        j = int(s[9])
        v = s[5]-2.0
        r = wp.pow(v*0.2387324,1.0/3.0)
        drops[j,0] = v
        drops[j,1] = p[0]
        drops[j,2] = z-1.95*r
        drops[j,3] = 0.40*s[3]/AT-22.0
        drops[j,4] = float(it)*DT
        drops[j,5] = -1.0
        s[5] = 2.0
        s[6] = 0.0
        s[9] += 1.0
    for i in range(int(s[9])):
        if drops[i,5] < 0.0:
            v = drops[i,0]
            r = wp.pow(v*0.2387324,1.0/3.0)
            drops[i,3] -= 9810.0*DT
            drops[i,2] += drops[i,3]*DT
            if drops[i,2]-r < BOTTOM+s[8]/AREA+waves[1,N//2,N//2] and wp.abs(drops[i,1]-CUP_X)<R:
                drops[i,5] = float(it)*DT
                s[8] += v
                s[10] += 1.0
                impulse[1] += v
                impulse[2] += v*drops[i,3]
    # Immersed tip displacement rate drives the donor surface.
    if it > 0 and wet:
        outer = TIP_OUT + (BORE_OUT-TIP_OUT)*wp.min(head/TAPER,1.0)
        impulse[0] += PI*outer*outer*(ctrl[it-1][1]-z)

@wp.kernel
def advance(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
            inv_mass: wp.array(dtype=float), force: wp.array(dtype=wp.vec3),
            dv: wp.array(dtype=wp.vec3), s: wp.array(dtype=float),
            ctrl: wp.array(dtype=wp.vec3), tick: wp.array(dtype=int)):
    i = wp.tid()
    a = x[i]
    gap = ctrl[tick[0]][2]
    off = wp.max(wp.abs(a[2]-PLATE_Z)-PLATE_HALF,0.0)
    pen = wp.abs(a[0])-gap-EDGE*off*off
    normal = wp.vec3(wp.sign(a[0]),0.0,-2.0*EDGE*off*wp.sign(a[2]-PLATE_Z))
    contact = CONTACT*wp.max(pen,0.0)
    wp.atomic_add(s,13,contact)
    f = force[i]+s[4]*dv[i]-normal*contact
    if inv_mass[i] > 0.0:
        v[i] = (v[i]+DT*inv_mass[i]*f)/(1.0+DT*430.0)
        x[i] += DT*v[i]
    force[i] = wp.vec3(0.0)
    dv[i] = wp.vec3(0.0)

@wp.kernel
def next_step(tick: wp.array(dtype=int)):
    tick[0] += 1

@wp.func
def inside(i:int,j:int):
    return (float(i-N//2)*float(i-N//2)+float(j-N//2)*float(j-N//2))*DX*DX < R*R

@wp.func
def lap(u: wp.array3d(dtype=float), c:int,i:int,j:int):
    acc = float(0.0)
    for k in range(4):
        a = i + (k%2)*(k-2)
        b = j + ((k+1)%2)*(k-1)
        if inside(a,b):
            acc += u[c,a,b]-u[c,i,j]
    return acc/(DX*DX)

@wp.kernel
def waves_v(h: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
            curv: wp.array3d(dtype=float), imp: wp.array(dtype=float),
            shape: wp.array3d(dtype=float)):
    c,i,j = wp.tid()
    if inside(i,j):
        # Linear dispersive gravity-capillary waves, effective depth 1.3 mm.
        a = 12753.0*curv[c,i,j]-84500.0*lap(curv,c,i,j)+42.0*lap(w,c,i,j)
        w0 = w[c,i,j]+WDT*a
        if c==1:
            w0 += imp[2]*shape[1,i,j]*0.35
        # Staged through shape[2:4] to avoid a read/write race on velocity.
        shape[c+2,i,j] = w0/(1.0+WDT*6.0)

@wp.kernel
def waves_h(h: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
            imp: wp.array(dtype=float), shape: wp.array3d(dtype=float)):
    c,i,j = wp.tid()
    if inside(i,j):
        w[c,i,j] = shape[c+2,i,j]
        h[c,i,j] += WDT*w[c,i,j] + imp[c]*shape[0,i,j]*0.35

@wp.kernel
def curvature(h: wp.array3d(dtype=float), curv: wp.array3d(dtype=float)):
    c,i,j = wp.tid()
    if inside(i,j):
        curv[c,i,j] = lap(h,c,i,j)

@wp.kernel
def clear_impulse(imp: wp.array(dtype=float)):
    imp[wp.tid()] = 0.0

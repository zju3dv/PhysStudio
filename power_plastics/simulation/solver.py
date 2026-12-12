"""Power Plastics. Length = dx_s, time = dt, density = 77 kg/m^3."""
import warp as wp
import numpy as np

wp.set_module_options({"enable_backward": False})
S = wp.constant(80)
Y = wp.constant(61)
ORIGIN = wp.constant(wp.vec3(40.0, 8.0, 40.0))
I = wp.constant(wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
UP = wp.constant(wp.vec3(0.0, 1.0, 0.0))


@wp.struct
class State:
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    affine: wp.array(dtype=wp.mat33)
    fe: wp.array(dtype=wp.mat33)
    J: wp.array(dtype=float)
    v0: wp.array(dtype=float)
    rho: wp.array(dtype=float)
    scale: wp.array(dtype=float)
    center: wp.array(dtype=wp.vec3)
    base: wp.array(dtype=wp.vec3i)
    dinv: wp.array(dtype=wp.mat33)
    lag: wp.array(dtype=float)
    err: wp.array(dtype=float)
    weights: wp.array(dtype=float)
    kernel: wp.array(dtype=float)
    tidx: wp.array(dtype=int)
    sidx: wp.array(dtype=int)
    deriv: wp.array(dtype=wp.vec4)
    gram: wp.array(dtype=wp.mat33)
    rad: wp.array(dtype=float)
    toff: wp.array(dtype=int)
    soff: wp.array(dtype=int)
    nt: wp.array(dtype=int)
    ns: wp.array(dtype=int)
    side: wp.array(dtype=int)
    size: wp.array(dtype=int)
    tile: wp.array(dtype=int)
    link: wp.array(dtype=int)
    mass: wp.array(dtype=float)
    vel: wp.array(dtype=wp.vec3)
    air: wp.array(dtype=float)
    cap: wp.array(dtype=float)
    denom: wp.array(dtype=float)
    sj: wp.array(dtype=float)
    active: wp.array(dtype=int)
    rmin: wp.array(dtype=float)
    count: wp.array(dtype=int)
    tool: wp.array(dtype=wp.vec3)
    hand: wp.array(dtype=wp.vec4)
    scene: int
    gravity: float
    mu: float
    lam: float
    bulk: float
    yield_: float
    viscosity: float
    exponent: float
    ratio: int
    air_power: float


@wp.func
def hand_sdf(s: State, x: wp.vec3):
    q = 4.0 * (x + wp.vec3(20.0, 8.0, 16.0))
    if q[0] < 0.0 or q[0] >= 160.0 or q[1] < 0.0 or q[1] >= 104.0 or q[2] < 0.0 or q[2] >= 128.0:
        return wp.vec4(0.0, 1.0, 0.0, 100.0)
    i = int(q[0])
    j = int(q[1])
    k = int(q[2])
    r = q - wp.vec3(float(i), float(j), float(k))
    a = wp.vec4(0.0)
    for u in range(2):
        for v in range(2):
            for w in range(2):
                factor = (
                    (1.0 - wp.abs(r[0] - float(u)))
                    * (1.0 - wp.abs(r[1] - float(v)))
                    * (1.0 - wp.abs(r[2] - float(w)))
                )
                a += factor * s.hand[((i + u) * 105 + j + v) * 129 + k + w]
    return a


@wp.func
def radius(vol: float):
    return wp.pow(vol * 0.2387324146, 0.3333333333)


@wp.func
def hex_normal(x: wp.vec3):
    a = wp.round(wp.atan2(x[2], x[0]) * 0.95492965855) * 1.0471975512
    return wp.vec3(wp.cos(a), 0.0, wp.sin(a))


@wp.func
def boundary(s: State, x: wp.vec3):
    # Signed clearance and gradient into the allowed region.
    d = x[1]
    n = UP
    if s.scene == 0 and x[1] < 13.0:
        b = hex_normal(x)
        h = 12.0 - wp.dot(x, b)
        if h < d:
            d = h
            n = -b
    elif s.scene == 1:
        # Both sides of a ceramic shell with a rounded rim and solid base.
        u = wp.vec3(x[0], 0.0, x[2])
        r = wp.length(u)
        t = wp.clamp(((r - 10.5) * 0.8 + x[1]) / 1.64, 0.0, 5.0)
        e = (r - 10.5 - 0.8 * t) * wp.normalize(u) + (x[1] - t) * UP
        h = wp.length(e) - 0.42
        if h < d:
            d = h
            n = wp.normalize(e)
    elif s.scene == 2:
        d = x[1] + 5.0
        a = hand_sdf(s, x)
        if a[3] < d:
            d = a[3]
            n = wp.normalize(wp.vec3(a[0], a[1], a[2]))
    return wp.vec4(n[0], n[1], n[2], d)


@wp.func
def contact(s: State, x: wp.vec3, v: wp.vec3, margin: float):
    b = boundary(s, x)
    n = wp.vec3(b[0], b[1], b[2])
    vn = wp.dot(n, v)
    if b[3] < margin and vn < 0.0:
        tangent = v - vn * n
        return wp.max(0.0, 1.0 - 0.12 * wp.abs(vn) / (wp.length(tangent) + 1.0e-6)) * tangent
    return v


@wp.func
def world(b: wp.vec3i):
    return wp.vec3(float(b[0]), float(b[1]), float(b[2])) - ORIGIN


# Nonnegative floats preserve integer order. Need the actual old value for
# first-touch registration; Warp 1.6.2 CUDA float atomic_min returns the new one.
@wp.func_native(
    """
    #ifdef __CUDA_ARCH__
    return __int_as_float(atomicMin((int*)&a[j],__float_as_int(v)));
    #else
    return 0.f;
    #endif
"""
)
def air_min(a: wp.array(dtype=float), j: int, v: float) -> float:
    ...


# Each row is owned by one full CUDA warp. These collectives are reached by
# all 32 lanes, including the padding lanes on the last chunk of a row.
@wp.func_native(
    """
    #ifdef __CUDA_ARCH__
    for (int i=16; i>0; i/=2) x+=__shfl_xor_sync(0xffffffff,x,i);
    #endif
    return x;
"""
)
def reduce32(x: float) -> float:
    ...


@wp.func_native(
    """
    #ifdef __CUDA_ARCH__
    return __ballot_sync(0xffffffff, flag);
    #else
    return 0;
    #endif
"""
)
def ballot(flag: int) -> int:
    ...


@wp.func_native(
    """
    #ifdef __CUDA_ARCH__
    return __popc(mask & ((1ull<<lane)-1ull));
    #else
    return 0;
    #endif
"""
)
def prefix(mask: int, lane: int) -> int:
    ...


@wp.func_native(
    """
    #ifdef __CUDA_ARCH__
    return atomicExch(&heads[index],p);
    #else
    return -1;
    #endif
"""
)
def push(heads: wp.array(dtype=int), index: int, p: int) -> int:
    ...


@wp.func_native(
    """
    #ifdef __CUDA_ARCH__
    __syncwarp();
    #endif
"""
)
def warp_sync():
    ...


@wp.func
def reduce3(v: wp.vec3):
    return wp.vec3(reduce32(v[0]), reduce32(v[1]), reduce32(v[2]))


@wp.func
def reduce9(a: wp.mat33):
    return wp.mat33(
        reduce32(a[0, 0]),
        reduce32(a[0, 1]),
        reduce32(a[0, 2]),
        reduce32(a[1, 0]),
        reduce32(a[1, 1]),
        reduce32(a[1, 2]),
        reduce32(a[2, 0]),
        reduce32(a[2, 1]),
        reduce32(a[2, 2]),
    )


@wp.kernel
def prepare(s: State):
    p = wp.tid()
    r = radius(s.v0[p] * s.J[p])
    s.rad[p] = r
    wp.atomic_min(s.rmin, 0, r)
    s.lag[p] = 0.0


@wp.kernel
def layout(s: State):
    p = wp.tid()
    # Number of lattice sites in a ball is bounded by the ball dilated
    # by a half-cell diagonal. Integer offsets allocate disjoint row ranges.
    R = 4.24264068712 * s.rad[p] / s.rmin[0]
    a = R + 0.867
    capacity = (int(4.188791 * a * a * a) + 32) / 32 * 32
    s.toff[p] = wp.atomic_add(s.size, 0, capacity)
    ratio = s.ratio
    x = float(ratio) * (s.x[p] + ORIGIN)
    # Include both endpoints of every linear basis function with nonzero support.
    lo = wp.vec3i(0)
    width = int(0)
    for axis in range(3):
        left = int(wp.ceil(x[axis] - R - 0.0001)) / ratio
        right = (int(wp.floor(x[axis] + R + 0.0001)) + ratio - 1) / ratio
        lo[axis] = wp.max(0, left)
        width = wp.max(width, right - lo[axis] + 1)
    s.base[p] = lo
    s.side[p] = width
    s.soff[p] = wp.atomic_add(s.size, 1, (width * width * width + 31) / 32 * 32)
    wp.atomic_max(s.size, 2, width)


@wp.kernel
def build(s: State, tw: int, nx: int, ny: int):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    ratio = s.ratio
    x = float(ratio) * (s.x[p] + ORIGIN)
    a = s.rad[p] / s.rmin[0]
    eps = 2.0 * a * a
    R = wp.sqrt(9.0 * eps)
    side = int(wp.ceil(2.0 * R + 0.0002)) + 1
    b = wp.vec3i(
        int(wp.ceil(x[0] - R - 0.0001)), int(wp.ceil(x[1] - R - 0.0001)), int(wp.ceil(x[2] - R - 0.0001))
    )
    length = int(0)
    for chunk in range((side * side * side + 31) / 32):
        k = chunk * 32 + lane
        i = b[0] + k / (side * side)
        j = b[1] + k / side % side
        l = b[2] + k % side
        d = wp.length_sq(wp.vec3(float(i), float(j), float(l)) - x)
        valid = (
            d <= 9.0 * eps
            and i >= 0
            and i <= (S - 1) * ratio
            and j >= 0
            and j <= (Y - 1) * ratio
            and l >= 0
            and l <= (S - 1) * ratio
        )
        m = ballot(int(valid))
        if valid:
            t = (i * Y * ratio + j) * S * ratio + l
            off = s.toff[p] + length + prefix(m, lane)
            s.tidx[off] = t
            s.kernel[off] = wp.exp(-d / eps)
            z = wp.min(1.0, wp.sqrt(d) / (2.0 * float(ratio) * s.rad[p]))
            if s.air_power != 1.0:
                z = wp.pow(z, s.air_power)
            old = air_min(s.air, t, z)
            if old > 1.0:
                s.active[wp.atomic_add(s.size, 3, 1)] = t
        length += prefix(m, 32)
    if lane == 0:
        s.nt[p] = length
        q = s.base[p]
        tile = ((q[0] / tw) * ny + q[1] / tw) * nx + q[2] / tw
        s.link[p] = push(s.tile, tile, p)


@wp.kernel
def mask(s: State):
    k = wp.tid()
    if k >= s.size[3]:
        return
    j = s.active[k]
    r = s.ratio
    f = float(r)
    x = wp.vec3(float(j / (S * Y * r * r)), float(j / (S * r) % (Y * r)), float(j % (S * r))) / f - ORIGIN
    s.cap[j] = wp.clamp(0.5 + f * boundary(s, x)[3], 0.0, 1.0) / (f * f * f)


@wp.kernel
def cols(s: State):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    a = s.toff[p]
    for i in range(a + lane, a + s.nt[p], 32):
        wp.atomic_add(s.denom, s.tidx[i], s.scale[p] * s.kernel[i])


@wp.kernel
def invert(s: State):
    k = wp.tid()
    if k < s.size[3]:
        j = s.active[k]
        s.sj[j] = s.cap[j] / (s.denom[j] + s.cap[j] * s.air[j])
        s.denom[j] = 0.0


@wp.kernel
def rows(s: State):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    a = s.toff[p]
    total = float(0.0)
    for i in range(a + lane, a + s.nt[p], 32):
        total += s.kernel[i] * s.sj[s.tidx[i]]
    t = reduce32(total)
    if lane == 0:
        vol = s.v0[p] * s.J[p]
        s.err[p] = wp.abs(t * s.scale[p] / vol - 1.0)
        s.scale[p] = vol / wp.max(t, 1.0e-24)


@wp.kernel
def integrate(s: State):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    r = s.ratio
    f = float(r)
    base = s.base[p]
    a = s.toff[p]
    d = s.side[p]
    for i in range(a + lane, a + s.nt[p], 32):
        j = s.tidx[i]
        q = s.kernel[i] * s.sj[j] * s.scale[p] / (s.v0[p] * s.J[p])
        x = j / (S * Y * r * r)
        y = j / (S * r) % (Y * r)
        z = j % (S * r)
        t = wp.vec3(float(x % r), float(y % r), float(z % r)) / f
        b = s.soff[p] + ((x / r - base[0]) * d + y / r - base[1]) * d + z / r - base[2]
        for u in range(2):
            for v in range(2):
                for w in range(2):
                    factor = (
                        (1.0 - wp.abs(t[0] - float(u)))
                        * (1.0 - wp.abs(t[1] - float(v)))
                        * (1.0 - wp.abs(t[2] - float(w)))
                    )
                    if factor > 0.0:
                        wp.atomic_add(s.weights, b + (u * d + v) * d + w, q * factor)


@wp.kernel
def moments(s: State):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    c = wp.vec3(0.0)
    M = wp.mat33(0.0)
    d = s.side[p]
    h = float(d - 1) * 0.5
    b = s.soff[p]
    length = int(0)
    for chunk in range((d * d * d + 31) / 32):
        k = chunk * 32 + lane
        w = s.weights[b + k]
        m = ballot(int(w > 0.0))
        if w > 0.0:
            cell = wp.vec3i(k / (d * d), k / d % d, k % d)
            r = wp.vec3(float(cell[0]), float(cell[1]), float(cell[2])) - wp.vec3(h)
            c += w * r
            M += w * wp.outer(r, r)
            t = s.base[p] + cell
            j = (t[0] * Y + t[1]) * S + t[2]
            dst = b + length + prefix(m, lane)
            s.sidx[dst] = j
            s.deriv[dst] = wp.vec4(r[0], r[1], r[2], w)
        length += prefix(m, 32)
    c = reduce3(c)
    M = reduce9(M)
    D = wp.inverse(M - wp.outer(c, c) + 1.0e-7 * I)
    if lane == 0:
        s.ns[p] = length
        s.center[p] = c + wp.vec3(h)
        s.dinv[p] = D
    warp_sync()
    for i in range(b + lane, b + length, 32):
        a = s.deriv[i]
        w = a[3]
        r = wp.vec3(a[0], a[1], a[2]) - c
        g = w * (D * r)
        s.deriv[i] = wp.vec4(g[0], g[1], g[2], w)
        j = s.sidx[i]
        mass = w * s.v0[p] * s.rho[p]
        wp.atomic_add(s.mass, j, mass)
        wp.atomic_add(s.vel, j, mass * (s.v[p] + s.affine[p] * r))


@wp.kernel
def grid(s: State, first: int):
    i = wp.tid()
    m = s.mass[i]
    if m > 0.0:
        v = s.vel[i]
        if first == 1:
            v = v / m - s.gravity * UP
        x = world(wp.vec3i(i / (S * Y), i / S % Y, i % S))
        s.vel[i] = contact(s, x, v, 0.42)


@wp.kernel
def gram(s: State):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    b = s.soff[p]
    M = wp.mat33(0.0)
    for i in range(b + lane, b + s.ns[p], 32):
        a = s.deriv[i]
        g = wp.vec3(a[0], a[1], a[2])
        M += wp.outer(g, g) / s.mass[s.sidx[i]]
    M = reduce9(M)
    if lane == 0:
        s.gram[p] = M


@wp.func
def log_svd(f: wp.mat33):
    u = wp.mat33(0.0)
    v = wp.mat33(0.0)
    sig = wp.vec3(0.0)
    wp.svd3(f, u, sig, v)
    e = wp.vec3(wp.log(wp.max(0.25, sig[0])), wp.log(wp.max(0.25, sig[1])), wp.log(wp.max(0.25, sig[2])))
    return u, e, v


@wp.func
def grad(s: State, p: int, lane: int):
    A = wp.mat33(0.0)
    v = wp.vec3(0.0)
    b = s.soff[p]
    for i in range(b + lane, b + s.ns[p], 32):
        a = s.deriv[i]
        z = s.vel[s.sidx[i]]
        v += a[3] * z
        A += wp.outer(z, wp.vec3(a[0], a[1], a[2]))
    return reduce3(v), reduce9(A)


@wp.kernel
def xpbd(s: State, color: int, nx: int, ny: int, relax: float):
    # Tiles of one color are separated by three whole tiles in at least
    # one axis. Their node sets cannot overlap. Each warp consumes its
    # linked list serially, writing grid velocities before the next read.
    k, lane = wp.tid()
    x = k / ((nx / 4) * (ny / 4)) * 4 + color / 16
    y = k / (nx / 4) % (ny / 4) * 4 + color / 4 % 4
    z = k % (nx / 4) * 4 + color % 4
    p = s.tile[(x * ny + y) * nx + z]
    while p >= 0:
        ignored, A = grad(s, p, lane)
        L = I + A
        tau = wp.mat33(0.0)
        C = float(0.0)
        if s.rho[p] > 2.0:
            j = s.J[p] * wp.determinant(L)
            C = wp.sqrt(s.bulk) * (j - 1.0)
            tau = wp.sqrt(s.bulk) * j * I
        else:
            u, e, r = log_svd(L * s.fe[p])
            tr = e[0] + e[1] + e[2]
            C = wp.sqrt(2.0 * s.mu * wp.dot(e, e) + s.lam * tr * tr + 1.0e-16)
            tau = u * wp.diag((2.0 * s.mu * e + s.lam * tr * wp.vec3(1.0)) / C) * wp.transpose(u)
        H = tau * wp.transpose(wp.inverse(L))
        G = wp.ddot(H * s.gram[p], H)
        alpha = 1.0 / s.v0[p]
        dl = -relax * (C + alpha * s.lag[p]) / (G + alpha)
        warp_sync()
        if lane == 0:
            s.lag[p] += dl
        b = s.soff[p]
        for i in range(b + lane, b + s.ns[p], 32):
            a = s.deriv[i]
            node = s.sidx[i]
            g = H * wp.vec3(a[0], a[1], a[2])
            s.vel[node] = s.vel[node] + (dl / s.mass[node]) * g
        warp_sync()
        p = s.link[p]


@wp.kernel
def advance(s: State):
    p, lane = wp.tid()
    if p >= s.count[0]:
        return
    v, A = grad(s, p, lane)
    if lane != 0:
        return
    L = I + A
    if s.rho[p] > 2.0:
        s.J[p] = wp.determinant(L) * s.J[p]
    else:
        u, e, r = log_svd(L * s.fe[p])
        tr = e[0] + e[1] + e[2]
        dev = e - (e[0] + e[1] + e[2]) / 3.0 * wp.vec3(1.0)
        norm = wp.length(dev)
        trial = 2.0 * s.mu * norm
        excess = wp.max(0.0, trial - 0.81649658 * s.yield_)
        if excess > 0.0:
            # Backward Euler radial return for Herschel-Bulkley flow.
            gamma = excess / (2.0 * s.mu + s.viscosity)
            if s.exponent != 1.0 and s.viscosity > 0.0:
                lo = float(0.0)
                hi = excess / (2.0 * s.mu)
                for q in range(14):
                    gamma = 0.5 * (lo + hi)
                    if 2.0 * s.mu * gamma + s.viscosity * wp.pow(gamma, s.exponent) > excess:
                        hi = gamma
                    else:
                        lo = gamma
            dev *= wp.max(0.0, 1.0 - gamma / norm)
        e = dev + (tr / 3.0) * wp.vec3(1.0)
        s.fe[p] = u * wp.diag(wp.vec3(wp.exp(e[0]), wp.exp(e[1]), wp.exp(e[2]))) * wp.transpose(r)
        s.J[p] = wp.exp(tr)
    x = world(s.base[p]) + s.center[p] + v
    margin = 0.84 * radius(s.v0[p] * s.J[p])
    # Project residual penetrations, including vertices between container faces.
    for q in range(3):
        b = boundary(s, x)
        if b[3] < margin:
            v = contact(s, x, v, margin)
            x += (margin - b[3]) * wp.vec3(b[0], b[1], b[2])
    s.x[p] = x
    s.v[p] = v
    s.affine[p] = A


class Simulator:
    def __init__(self, cfg, x, v, volume, rho):
        self.s = s = State()
        self.n = n = len(x)
        self.cfg = cfg
        s.x = wp.array(x, dtype=wp.vec3)
        s.v = wp.array(v, dtype=wp.vec3)
        s.v0 = wp.array(volume, dtype=float)
        s.rho = wp.array(rho, dtype=float)
        s.fe = wp.full(n, value=I, dtype=wp.mat33)
        s.affine = wp.zeros(n, dtype=wp.mat33)
        s.J = wp.ones(n, dtype=float)
        s.scale = wp.full(n, value=0.18, dtype=float)
        s.center = wp.zeros(n, dtype=wp.vec3)
        s.base = wp.zeros(n, dtype=wp.vec3i)
        s.dinv = wp.zeros(n, dtype=wp.mat33)
        s.lag = wp.zeros(n, dtype=float)
        s.err = wp.zeros(n, dtype=float)
        s.ratio = int(cfg.get("t_ratio", 2))
        s.air_power = float(cfg.get("air_power", 1.0))
        self.ns = S * S * Y
        self.nt = self.ns * s.ratio**3
        s.gram = wp.empty(n, dtype=wp.mat33)
        for field in ("soff", "toff", "ns", "nt", "side", "link"):
            setattr(s, field, wp.empty(n, dtype=int))
        s.size = wp.zeros(4, dtype=int)
        s.tile = wp.empty(80 * 64 * 80, dtype=int)
        s.rad = wp.empty(n, dtype=float)
        s.active = wp.empty(self.nt, dtype=int)
        s.mass = wp.zeros(self.ns, dtype=float)
        s.vel = wp.zeros(self.ns, dtype=wp.vec3)
        s.hand = wp.empty(1, dtype=wp.vec4)
        if cfg["id"] == 2:
            from .hand import hand_volume

            s.hand = wp.array(hand_volume(), dtype=wp.vec4)
        for field in ("air", "cap", "denom", "sj"):
            setattr(s, field, wp.zeros(self.nt, dtype=float))
        s.rmin = wp.ones(1, dtype=float)
        s.count = wp.full(1, n, dtype=int)
        s.tool = wp.zeros(2, dtype=wp.vec3)
        s.scene = cfg["id"]
        h, dt = cfg["h"], cfg["dt"]
        unit = (dt / h) ** 2 / 77.0
        E, nu = cfg["E"] * unit, cfg["nu"]
        s.gravity = 9.81 * dt**2 / h
        s.mu = E / (2 * (1 + nu))
        s.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        s.bulk = cfg["bulk"] * unit
        s.yield_ = cfg["yield_stress"] * unit
        s.exponent = cfg["exponent"]
        s.viscosity = cfg["eta"] * unit / (dt**s.exponent)
        self.sinkhorn_tol = float(cfg.get("sinkhorn_tol", 0.0))
        self.sinkhorn_max = int(cfg.get("sinkhorn_max", 512))
        if self.sinkhorn_tol > 0.0 and not 0 < cfg["sinkhorn"] <= self.sinkhorn_max:
            raise ValueError("Expected 0 < sinkhorn <= sinkhorn_max")
        self.last_sinkhorn = 0
        self.graphs = {}
        self.capacity = (0, 0)

    def reserve(self, t, ss):
        if t > self.capacity[0] or ss > self.capacity[1]:
            t = max(self.capacity[0], int(t * 1.3))
            ss = max(self.capacity[1], int(ss * 1.3))
            s = self.s
            self.graphs.clear()
            s.tidx = wp.empty(t, dtype=int)
            s.kernel = wp.empty(t, dtype=float)
            s.sidx = wp.empty(ss, dtype=int)
            s.weights = wp.empty(ss, dtype=float)
            s.deriv = wp.empty(ss, dtype=wp.vec4)
            self.capacity = (t, ss)

    def kernels(self, n, tw, phase="full", passes=None):
        s = self.s
        nx = ((S + 4 * tw - 1) // (4 * tw)) * 4
        ny = ((Y + 4 * tw - 1) // (4 * tw)) * 4

        def call(f, d, *args):
            wp.launch(f, d, inputs=[s, *args], block_dim=256)

        if phase in ("full", "start"):
            s.air.fill_(2.0)
            s.vel.zero_()
            s.mass.zero_()
            s.weights.zero_()
            s.tile.fill_(-1)
            call(build, (n, 32), tw, nx, ny)
        limit = min(self.nt, self.capacity[0])
        if phase in ("full", "start"):
            call(mask, limit)
        if phase != "finish":
            for j in range(self.cfg["sinkhorn"] if passes is None else passes):
                call(cols, (n, 32))
                call(invert, limit)
                call(rows, (n, 32))
        if phase in ("start", "repeat"):
            return
        call(integrate, (n, 32))
        call(moments, (n, 32))
        call(grid, self.ns, 1)
        call(gram, (n, 32))
        for sweep in range(self.cfg["iterations"]):
            for g in range(64):
                call(xpbd, (nx * ny * nx // 64, 32), g, nx, ny, float(self.cfg.get("relax", 1.0)))
            call(grid, self.ns, 0)
        call(advance, (n, 32))

    def step(self, n, tool):
        s = self.s
        s.tool.assign(np.array(tool, dtype="f"))
        s.count.fill_(int(n))
        s.size.zero_()
        s.rmin.fill_(1.0e10)
        wp.launch(prepare, n, [s])
        wp.launch(layout, n, [s])
        t, ss, side, _ = map(int, s.size.numpy())
        if side <= 0 or t <= 0 or ss <= 0:
            raise RuntimeError("Invalid volume or sparse allocation size")
        self.reserve(t, ss)
        tw = (side + 1) // 3
        padded = min(self.n, ((n + 8191) // 8192) * 8192)

        def launch(phase, passes=None):
            key = (padded, tw, phase, passes)
            if key not in self.graphs:
                with wp.ScopedCapture() as cap:
                    self.kernels(padded, tw, phase, passes)
                self.graphs[key] = cap.graph
            wp.capture_launch(self.graphs[key])

        batch = self.cfg["sinkhorn"]
        self.last_sinkhorn = batch
        if self.sinkhorn_tol <= 0.0:
            launch("full")
            return
        # Check the final pre-normalization row imbalance in each batch.
        # Keep the same geometry and scales until transport has converged.
        launch("start")
        while True:
            err = float(s.err.numpy()[:n].max())
            if np.isfinite(err) and err <= self.sinkhorn_tol:
                break
            additional = min(batch, self.sinkhorn_max - self.last_sinkhorn)
            if additional <= 0 or not np.isfinite(err):
                raise RuntimeError(f"Transport stalled at {err} after {self.last_sinkhorn} iterations")
            launch("repeat", additional)
            self.last_sinkhorn += additional
        launch("finish")

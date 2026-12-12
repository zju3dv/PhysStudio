"""Warp implementation of the staggered AnisoMPM update.

The damage Laplacian uses the tensor product of cubic splines. Mechanics
supports both a quadratic grid (released configuration) and a cubic grid.
The particle states are sorted for locality once, before the first step.
"""
import warp as wp
from .model import Material, eye, criterion, evolve, kirchhoff

wp.set_module_options({"enable_backward": False, "max_unroll": 4})


@wp.struct
class State:
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    F: wp.array(dtype=wp.mat33)
    d: wp.array(dtype=float)
    h: wp.array(dtype=float)
    mat: wp.array(dtype=wp.int32)
    props: wp.array(dtype=Material)
    failures: wp.array(dtype=wp.int32)


@wp.struct
class Grid:
    nx: int
    ny: int
    nz: int
    dx: float
    idh: float
    offset: wp.vec3
    mass_min: float
    mass: wp.array(dtype=float)
    momentum: wp.array(dtype=wp.vec3)
    damage: wp.array(dtype=float)
    weight: wp.array(dtype=float)


@wp.struct
class Settings:
    steps: wp.array(dtype=int)
    dt: float
    t0: float
    gravity: float
    floor: float
    friction: float
    history: int
    zeta: float
    l2: float
    scene: int
    cubic: int
    t_grip: float
    grip_radius: float
    speed: float
    lift: float
    stop: float
    bias: wp.vec3
    right: wp.vec4


@wp.func
def cubic(t: float):
    # t in [0,1)
    u = 1.0 - t
    return (1.0 / 6.0) * wp.vec4(
        u * u * u,
        4.0 - 6.0 * t * t + 3.0 * t * t * t,
        4.0 - 6.0 * u * u + 3.0 * u * u * u,
        t * t * t,
    )


@wp.func
def d_cubic(t: float):
    u = 1.0 - t
    return wp.vec4(-0.5 * u * u, -2.0 * t + 1.5 * t * t, 2.0 * u - 1.5 * u * u, 0.5 * t * t)


@wp.func
def dd_cubic(t: float):
    return wp.vec4(1.0 - t, 3.0 * t - 2.0, 1.0 - 3.0 * t, t)


@wp.func
def weights(t: float, n: int):
    if n == 4:
        return cubic(t), d_cubic(t)
    return wp.vec4(
        0.5 * (0.5 - t) * (0.5 - t), 0.75 - t * t, 0.5 * (0.5 + t) * (0.5 + t), 0.0
    ), wp.vec4(t - 0.5, -2.0 * t, t + 0.5, 0.0)


@wp.func
def lattice(x: wp.vec3, g: Grid, n: int):
    u = x * g.idh + g.offset
    r = u + wp.vec3(0.5 * float(4 - n))
    a = wp.vec3(wp.floor(r[0]), wp.floor(r[1]), wp.floor(r[2]))
    b = (int(a[0]) - 1) * g.ny * g.nz + (int(a[1]) - 1) * g.nz + int(a[2]) - 1
    return b, u - a


@wp.func
def valid(x: wp.vec3, g: Grid):
    k = x * g.idh + g.offset
    return (
        k[0] >= 1.0
        and k[1] >= 1.0
        and k[2] >= 1.0
        and k[0] < float(g.nx - 2)
        and k[1] < float(g.ny - 2)
        and k[2] < float(g.nz - 2)
    )


@wp.kernel
def scatter_phase(s: State, g: Grid):
    p = wp.tid()
    x = s.x[p]
    if not valid(x, g):
        wp.atomic_add(s.failures, 0, 1)
        return
    b, t = lattice(x, g, 4)
    wx = cubic(t[0])
    wy = cubic(t[1])
    wz = cubic(t[2])
    d = s.d[p]
    for e in range(16):
        i = e >> 2
        j = e & 3
        node = b + (i * g.ny + j) * g.nz
        xy = wx[i] * wy[j]
        for k in range(4):
            w = xy * wz[k]
            wp.atomic_add(g.damage, node + k, w * d)
            wp.atomic_add(g.weight, node + k, w)


@wp.kernel
def normalize_phase(g: Grid):
    n = wp.tid()
    g.damage[n] = g.damage[n] / wp.max(1.0e-25, g.weight[n])


@wp.func
def laplacian(x: wp.vec3, g: Grid):
    b, t = lattice(x, g, 4)
    wx = cubic(t[0])
    wy = cubic(t[1])
    wz = cubic(t[2])
    sx = dd_cubic(t[0])
    sy = dd_cubic(t[1])
    sz = dd_cubic(t[2])
    lap = float(0.0)
    for e in range(16):
        i = e >> 2
        j = e & 3
        node = b + (i * g.ny + j) * g.nz
        xy = wx[i] * wy[j]
        ddxy = wx[i] * sy[j] + sx[i] * wy[j]
        for k in range(4):
            lap += (ddxy * wz[k] + xy * sz[k]) * g.damage[node + k]
    return lap


@wp.kernel
def phase(s: State, g: Grid, c: Settings):
    p = wp.tid()
    x = s.x[p]
    if not valid(x, g):
        return
    m = s.props[s.mat[p]]
    if m.sigc <= 0.0:
        return
    lap = laplacian(x, g)
    phi = criterion(s.F[p], m)
    d, h = evolve(s.d[p], s.h[p], phi, c.l2 * lap, c.dt / m.eta, c.zeta, c.history)
    s.d[p] = d
    s.h[p] = h


@wp.kernel
def scatter_momentum(s: State, g: Grid, c: Settings):
    p = wp.tid()
    x = s.x[p]
    if not valid(x, g):
        return
    m = s.props[s.mat[p]]
    v = s.v[p]
    stress = kirchhoff(s.F[p], m, s.d[p])
    impulse = (-c.dt * m.volume * g.idh) * stress
    n = 3 + c.cubic
    b, t = lattice(x, g, n)
    wx, dx = weights(t[0], n)
    wy, dy = weights(t[1], n)
    wz, dz = weights(t[2], n)
    for i in range(n):
        for j in range(n):
            node = b + (i * g.ny + j) * g.nz
            xy = wx[i] * wy[j]
            gx = dx[i] * wy[j]
            gy = wx[i] * dy[j]
            for k in range(n):
                dm = xy * wz[k] * m.mass
                dw = wp.vec3(gx * wz[k], gy * wz[k], xy * dz[k])
                wp.atomic_add(g.mass, node + k, dm)
                wp.atomic_add(g.momentum, node + k, dm * v + impulse * dw)


@wp.func
def in_ball(x: wp.vec3, center: wp.vec3, r: float):
    return wp.length_sq(x - center) < r * r


@wp.func
def on_board(v: wp.vec3, mu: float):
    if v[1] < 0.0:
        h = wp.vec3(v[0], 0.0, v[2])
        return wp.max(0.0, 1.0 + mu * v[1] / wp.max(wp.length(h), 1.0e-12)) * h
    return v


@wp.func
def boundaries(x: wp.vec3, vel: wp.vec3, g: Grid, c: Settings, t: float):
    v = vel
    if x[1] <= c.floor:
        if c.scene == 3:
            v = wp.vec3()
        elif c.scene == 1:
            v = wp.vec3(v[0], 0.0, v[2])
        else:
            v = on_board(v, c.friction)
    a = wp.clamp(t - c.t_grip, 0.0, c.stop)
    speed = c.speed
    if t >= c.t_grip + c.stop:
        speed = 0.0
    if c.scene == 0 and t >= c.t_grip:
        if (
            x[0] >= 0.32
            and x[0] <= 0.42
            and x[1] >= -0.07
            and x[1] <= 0.13
            and x[2] >= -0.17
            and x[2] <= 0.13
        ):
            v = wp.vec3()
        center = wp.vec3(0.82, 0.04, -0.05) + c.bias + c.speed * a * wp.vec3(1.0, c.lift, 0.0)
        h = x - center
        if (
            h[0] * h[0] + h[2] * h[2] < c.grip_radius * c.grip_radius
            and wp.abs(h[1]) <= 0.05
            and x[1] > 0.0
        ):
            v = speed * wp.vec3(1.0, c.lift, 0.0)
    if c.scene == 1:
        left = x + wp.vec3(c.speed * a, 0.0, 0.0) - c.bias
        if (
            in_ball(left, wp.vec3(-0.08, 0.0, -0.20), c.grip_radius)
            or in_ball(left, wp.vec3(-0.19, 0.0, -0.12), c.grip_radius)
            or in_ball(left, wp.vec3(-0.22, 0.0, 0.01), c.grip_radius)
        ):
            v = wp.vec3(-speed, 0.0, 0.0)
        if in_ball(x, wp.vec3(c.right[0], 0.0, c.right[1]), c.grip_radius) or in_ball(
            x, wp.vec3(c.right[2], 0.0, c.right[3]), c.grip_radius
        ):
            v = wp.vec3()
    if c.scene == 3 and t >= c.t_grip:
        dir = wp.vec3(1.0, c.lift, 1.0)
        center = wp.vec3(-0.135, 0.198, -0.135) + c.bias + c.speed * a * dir
        if in_ball(x, center, c.grip_radius):
            v = speed * dir
    return v


@wp.kernel
def update_grid(g: Grid, c: Settings):
    i = wp.tid()
    m = g.mass[i]
    v = wp.vec3()
    if m > g.mass_min:
        t = c.t0 + c.dt * float(c.steps[0])
        x = (
            wp.vec3(float(i / (g.ny * g.nz)), float((i / g.nz) % g.ny), float(i % g.nz)) - g.offset
        ) * g.dx
        v = g.momentum[i] / m + wp.vec3(0.0, c.dt * c.gravity, 0.0)
        v = boundaries(x, v, g, c, t)
    g.momentum[i] = v


@wp.kernel
def gather(s: State, g: Grid, c: Settings):
    p = wp.tid()
    x = s.x[p]
    if not valid(x, g):
        return
    n = 3 + c.cubic
    b, t = lattice(x, g, n)
    wx, dx = weights(t[0], n)
    wy, dy = weights(t[1], n)
    wz, dz = weights(t[2], n)
    u = wp.vec3()
    grad = wp.mat33()
    for i in range(n):
        for j in range(n):
            node = b + (i * g.ny + j) * g.nz
            xy = wx[i] * wy[j]
            gx = dx[i] * wy[j]
            gy = wx[i] * dy[j]
            for k in range(n):
                v = g.momentum[node + k]
                dw = wp.vec3(gx * wz[k], gy * wz[k], xy * dz[k])
                u += v * (xy * wz[k])
                grad += wp.outer(v, dw)
    s.F[p] = (eye() + (c.dt * g.idh) * grad) * s.F[p]
    s.v[p] = u
    s.x[p] = x + c.dt * u


@wp.kernel
def advance(c: Settings):
    c.steps[0] = c.steps[0] + 1


def substep(s, g, c, device):
    npart = len(s.x)
    ngrid = len(g.mass)
    g.damage.zero_()
    g.weight.zero_()
    wp.launch(scatter_phase, npart, [s, g], device=device)
    wp.launch(normalize_phase, ngrid, [g], device=device)
    wp.launch(phase, npart, [s, g, c], device=device)
    g.mass.zero_()
    g.momentum.zero_()
    wp.launch(scatter_momentum, npart, [s, g, c], device=device)
    wp.launch(update_grid, ngrid, [g, c], device=device)
    wp.launch(gather, npart, [s, g, c], device=device)
    wp.launch(advance, 1, [c], device=device)

"""Periodic 3D MAC solver and divergence-compatible Lagrangian velocity reconstruction.

Units are set by the nozzle separation and axial speed. u[c,i,j,k] is
the c component on the low face of (i,j,k). All spatial differences below
are in cell units, except for the inverse-spacing factors in momentum().
"""
import math

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.struct
class Jet:
    h: float
    y0: float
    radius: float
    speed: float
    relax: float
    swirl: float
    forcing: float
    offset: float
    phase: float
    ratio: float
    visc: float
    hyper: float
    stop: float
    focus: float
    pulse: float
    oval: float
    lobes: float


@wp.func
def plus(a: int, n: int):
    if a + 1 == n:
        return int(0)
    return a + 1


@wp.func
def minus(a: int, n: int):
    if a == 0:
        return n - 1
    return a - 1


@wp.func
def drive(p: wp.vec3, q: Jet, t: float, a: int, local: float):
    # Two opposed, weakly perturbed round jets. Only the small inlet
    # balls are forced. The vortices in the interior are freely evolving.
    direction = 1.0
    if p[1] > 0.0:
        direction = -1.0
    x = (p[0] - direction * q.offset) / q.radius
    y = (p[1] + direction * q.y0) / q.radius
    z = p[2] / q.radius
    if x * x + y * y + z * z > 1.7:
        return float(0.0)
    ang = q.phase + 2.35 * direction + 5.3 * t
    e = q.forcing
    aspect = 0.085 * e + q.oval
    r2 = x * x * (1.0 + aspect * direction) + z * z * (1.0 - aspect * direction) + y * y
    # Smooth three-lobed nozzle lip. The shear layers break symmetry before
    # the collision, even when both nozzles have the same center line.
    r2 += (
        q.lobes
        * direction
        * (
            x * (x * x - 3.0 * z * z) * wp.cos(q.phase)
            + z * (3.0 * x * x - z * z) * wp.sin(q.phase)
        )
    )
    envelope = wp.smoothstep(0.0, 1.0, (1.10 - r2) * 2.35) * wp.smoothstep(0.0, 0.12, q.stop - t)
    g = q.speed
    if direction < 0.0:
        g *= q.ratio
    # An optional periodic source-pressure variation and radial convergence
    # control the shear layer at each nozzle. No force is applied downstream.
    g *= 1.0 + q.pulse * wp.cos(10.5 * t + q.phase + 0.93 * direction)
    speed = g * (
        1.0
        + e
        * (
            0.066 * wp.sin(ang * 2.8)
            + 0.033 * wp.cos(7.7 * t + direction)
            + 0.067 * wp.sin(ang + 3.5 * x + 4.8 * z) * wp.cos(3.7 * z - 2.4 * x + 17.0 * t)
        )
    )
    v = wp.vec3(
        -q.swirl * z + e * 0.037 * wp.cos(ang) - q.focus * x,
        direction,
        q.swirl * x + e * 0.029 * wp.sin(1.41 * ang) - q.focus * z,
    )
    return envelope * (speed * v[a] - local) / q.relax


@wp.kernel
def momentum(
    u: wp.array4d(dtype=float),
    u0: wp.array4d(dtype=float),
    output: wp.array4d(dtype=float),
    q: Jet,
    t: float,
    dt: float,
    blend: float,
):
    ai, j, k = wp.tid()
    nx = u.shape[1]
    a = ai / nx
    i = ai - a * nx
    n = wp.vec3i(nx, u.shape[2], u.shape[3])
    idx = wp.vec3i(i, j, k)
    local = u[a, i, j, k]
    p = (wp.vec3(idx) + wp.vec3(0.5) - 0.5 * wp.vec3(n)) * q.h
    p[a] -= 0.5 * q.h
    f = drive(p, q, t, a, local)
    convection = float(0.0)
    lap = float(0.0)
    damp = float(0.0)
    for b in range(3):
        lo = idx
        hi = idx
        lo[b] = minus(idx[b], n[b])
        hi[b] = plus(idx[b], n[b])
        fu = u[a, hi[0], hi[1], hi[2]]
        bu = u[a, lo[0], lo[1], lo[2]]
        # Average face velocities to each edge of the momentum control volume.
        hcross = hi
        hcross[a] = minus(hi[a], n[a])
        lcross = idx
        lcross[a] = minus(idx[a], n[a])
        outvel = u[b, hi[0], hi[1], hi[2]] + u[b, hcross[0], hcross[1], hcross[2]]
        invel = u[b, i, j, k] + u[b, lcross[0], lcross[1], lcross[2]]
        convection += (local + fu) * outvel - (bu + local) * invel
        curvature = fu + bu - 2.0 * local
        lap += curvature
        lo[b] = minus(lo[b], n[b])
        hi[b] = plus(hi[b], n[b])
        damp += (
            u[a, hi[0], hi[1], hi[2]] + u[a, lo[0], lo[1], lo[2]] - 2.0 * local - 4.0 * curvature
        )
    rate = f + (-0.25 * convection + (q.visc / q.h) * lap - q.hyper * damp) / q.h
    output[a, i, j, k] = u0[a, i, j, k] + blend * (local - u0[a, i, j, k] + dt * rate)


@wp.kernel
def divergence(u: wp.array4d(dtype=float), d: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    d[i, j, k] = (
        (u[0, plus(i, u.shape[1]), j, k] - u[0, i, j, k])
        + (u[1, i, plus(j, u.shape[2]), k] - u[1, i, j, k])
        + (u[2, i, j, plus(k, u.shape[3])] - u[2, i, j, k])
    )


@wp.kernel
def subtract_gradient(u: wp.array4d(dtype=float), p: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    val = p[i, j, k]
    u[0, i, j, k] -= val - p[minus(i, p.shape[0]), j, k]
    u[1, i, j, k] -= val - p[i, minus(j, p.shape[1]), k]
    u[2, i, j, k] -= val - p[i, j, minus(k, p.shape[2])]


@wp.func
def quadratic(s: float):
    return wp.vec3(0.5 * (0.5 - s) * (0.5 - s), 0.75 - s * s, 0.5 * (0.5 + s) * (0.5 + s))


@wp.func
def stencil(u: wp.array4d(dtype=float), p: wp.vec3):
    # For each normal component use a quadratic B-spline in its own
    # direction and a linear hat in the two transverse directions.
    # dB2/dx=B1(x+1/2)-B1(x-1/2) makes the trace exactly the interpolated
    # face-flux divergence. The caller keeps the stencil inside the box.
    a = wp.vec3i(p - wp.vec3(0.5))
    x = a[0]
    y = a[1]
    z = a[2]
    r = p - wp.vec3(a) - wp.vec3(0.5)
    qx = quadratic(r[0] - 0.5)
    qy = quadratic(r[1] - 0.5)
    qz = quadratic(r[2] - 0.5)
    vx = float(0.0)
    vy = float(0.0)
    vz = float(0.0)
    for l in range(3):
        vx += qx[l] * wp.lerp(
            wp.lerp(u[0, x + l, y, z], u[0, x + l, y, z + 1], r[2]),
            wp.lerp(u[0, x + l, y + 1, z], u[0, x + l, y + 1, z + 1], r[2]),
            r[1],
        )
        vy += qy[l] * wp.lerp(
            wp.lerp(u[1, x, y + l, z], u[1, x, y + l, z + 1], r[2]),
            wp.lerp(u[1, x + 1, y + l, z], u[1, x + 1, y + l, z + 1], r[2]),
            r[0],
        )
        vz += qz[l] * wp.lerp(
            wp.lerp(u[2, x, y, z + l], u[2, x, y + 1, z + l], r[1]),
            wp.lerp(u[2, x + 1, y, z + l], u[2, x + 1, y + 1, z + l], r[1]),
            r[0],
        )
    return wp.vec3(vx, vy, vz)


@wp.func
def velocity(u: wp.array4d(dtype=float), x: wp.vec3, h: float):
    size = wp.vec3(float(u.shape[1]), float(u.shape[2]), float(u.shape[3]))
    ijk = x / h + 0.5 * size
    # Guard the one-sided margin until max displacement is checked.
    for axis in range(3):
        ijk[axis] = wp.clamp(ijk[axis], 0.51, size[axis] - 1.51)
    return stencil(u, ijk)


@wp.kernel
def trace(
    u: wp.array4d(dtype=float),
    v: wp.array4d(dtype=float),
    x: wp.array(dtype=wp.vec3),
    h: float,
    dt: float,
):
    i = wp.tid()
    pos = x[i]
    a = velocity(u, pos, h)
    b = velocity(v, pos + dt * a, h)
    x[i] = pos + 0.5 * dt * (a + b)


@wp.kernel
def sample_velocity(
    u: wp.array4d(dtype=float), x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), h: float
):
    i = wp.tid()
    v[i] = velocity(u, x[i], h)


def as_wp(t):
    return wp.from_torch(t, dtype=wp.float32)


def initialize():
    wp.init()
    wp.set_device("cuda:0")
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))


class Mac:
    def __init__(self, shape, q):
        self.shape = tuple(shape)
        self.q = q
        self.buffers = [torch.zeros((3, *self.shape), device="cuda") for _ in range(3)]
        self.tmp = torch.empty(self.shape, device="cuda")
        k = [
            torch.arange(n if i < 2 else n // 2 + 1, device="cuda", dtype=torch.float64)
            * (math.pi / n)
            for i, n in enumerate(self.shape)
        ]
        a, b, c = [-4 * torch.sin(v).square() for v in k]
        lam = a[:, None, None] + b[None, :, None] + c[None, None, :]
        lam[0, 0, 0] = 1
        self.symbol = lam.reciprocal().float()
        self.symbol[0, 0, 0] = 0

    @property
    def u(self):
        return self.buffers[0]

    def div(self, u):
        wp.launch(divergence, self.shape, [as_wp(u), as_wp(self.tmp)])
        return self.tmp

    def project(self, u):
        # The projection uses the symbol of the discrete D G pair.
        spectrum = torch.fft.rfftn(self.div(u))
        spectrum.mul_(self.symbol)
        p = torch.fft.irfftn(spectrum, s=self.shape)
        wp.launch(subtract_gradient, self.shape, [as_wp(u), as_wp(p)])

    def step(self, x, t, dt):
        u, a, b = self.buffers
        n, m, l = self.shape
        for src, dst, time, blend in (
            (u, a, t, 1.0),
            (a, b, t + dt, 0.25),
            (b, a, t + dt * 0.5, 2.0 / 3.0),
        ):
            wp.launch(
                momentum, (3 * n, m, l), [as_wp(src), as_wp(u), as_wp(dst), self.q, time, dt, blend]
            )
            self.project(dst)
        if len(x):
            wp.launch(
                trace, len(x), [as_wp(u), as_wp(a), wp.from_torch(x, dtype=wp.vec3), self.q.h, dt]
            )
        self.buffers[0], self.buffers[1] = a, u

    def at(self, x):
        v = torch.empty_like(x)
        wp.launch(
            sample_velocity,
            len(x),
            [
                as_wp(self.u),
                wp.from_torch(x, dtype=wp.vec3),
                wp.from_torch(v, dtype=wp.vec3),
                self.q.h,
            ],
        )
        return v

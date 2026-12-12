"""Quasi-static articulated elastic strips. All state arrays also run on Warp CPU."""
import numpy as np
import warp as wp
from .model import DEFAULT_STEPS, fields, neighbors, plant, stem, smooth


@wp.func
def ramp(t: float):
    x = wp.clamp(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@wp.kernel
def transport(
    P: wp.array2d(dtype=float),
    pressure: wp.array2d(dtype=float),
    new: wp.array2d(dtype=float),
    opening: wp.array2d(dtype=float),
    later: wp.array2d(dtype=float),
    time: float,
    water: float,
    n: int,
    dt: float,
):
    i, j = wp.tid()
    s = (float(j) + 0.5) / float(n)
    p = pressure[i, j]
    prev = water
    if j > 0:
        prev = pressure[i, j - 1]
    nxt = pressure[i, wp.min(j + 1, n - 1)]
    rate = (time - P[i, 8]) / P[i, 9]
    demand = ramp(rate * 4.0) * (1.0 - ramp((rate - 0.78) * 4.0))
    # No-flux tip. Finite volumes of unit capacity. Stability bound D dt / dx² < 1/2.
    new[i, j] = p + dt * (5.0 * float(n * n) * (prev + nxt - 2.0 * p) - (0.32 + 0.47 * demand) * p)
    # Irreversible tissue yield. Late distal growth controls tip curvature.
    yield_rate = wp.clamp((p - 0.23) / 0.70, 0.0, 1.0)
    target = ramp((rate - 0.10 * s) / 0.90)
    distal = ramp((rate - 0.36 - 0.1 * s) / 0.66)
    opening[i, j] += dt * 38.0 * wp.max(0.0, target - opening[i, j]) * yield_rate
    later[i, j] += dt * 33.0 * wp.max(0.0, distal - later[i, j]) * yield_rate


@wp.kernel
def equilibrium(
    P: wp.array2d(dtype=float),
    pairs: wp.array2d(dtype=int),
    bud: wp.array2d(dtype=float),
    drive: wp.array2d(dtype=float),
    apex: wp.array2d(dtype=float),
    grow: wp.array2d(dtype=float),
    later: wp.array2d(dtype=float),
    theta: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
    pos: wp.array2d(dtype=wp.vec2),
    n: int,
    size: float,
    gravity: float,
    stiffness: float,
    contact: wp.array2d(dtype=float),
):
    i = wp.tid()
    # Integrate stretched segment tangents in the meridional plane.
    x = P[i, 1] * size
    z = P[i, 2] * size
    pos[i, 0] = wp.vec2(x, z)
    L = P[i, 3] * size
    for j in range(n):
        dl = L * (0.86 + 0.14 * grow[i, j]) / float(n)
        x += dl * wp.sin(theta[i, j])
        z += dl * wp.cos(theta[i, j])
        pos[i, j + 1] = wp.vec2(x, z)
    # Accumulate distal gravity and compressive whorl torques about each hinge.
    load = float(0.0)
    distal = float(0.0)
    q = float(0.0)
    for k in range(n):
        j = n - 1 - k
        s = (float(j) + 0.5) / float(n)
        distal += pos[i, j + 1][0]
        lever = (distal - float(k + 1) * pos[i, j][0]) / L
        load += gravity * wp.pow(L / 70.0, 3.0) * lever / float(n * n)
        # Adjacent layers oppose overtaking in angle, with allowance from radial spacing.
        p = float(0.0)
        for h in range(2):
            b = pairs[i, h]
            if b >= 0:
                sign = 1.0 - float(h) * 2.0
                gap = wp.abs(P[i, 1] - P[b, 1]) / (s * P[i, 3] + 2.0)
                p += sign * wp.max(0.0, sign * (theta[i, j] - theta[b, j]) - gap + 0.012)
        contact[i, j] = wp.abs(p)
        q -= 1.75 * p / float(n)
        stiffness_j = (1.15 - 0.74 * s) * stiffness
        delta = (load + q) / (float(n) * stiffness_j)
        if j == 0:
            delta *= 2.0
        out[i, j] = bud[i, j] + drive[i, j] * grow[i, j] + apex[i, j] * later[i, j] + delta
    # Soft strips have a larger angular response to the same neighbor penalty.
    # Reduce the relaxation factor with the stiffness to avoid alternating updates.
    relax = 0.47 * wp.min(1.0, stiffness)
    angle = float(0.0)
    for j in range(n):
        angle += out[i, j]
        out[i, j] = theta[i, j] + relax * (angle - theta[i, j])


class Anthesis:
    def __init__(self, c, device="cuda:0", segments=24):
        if not 0 <= c["water"] <= 1 or not 0.4 <= c["stiffness"] <= 10:
            raise ValueError("Use water in [0,1] and stiffness in [0.4,10]")
        self.c = c
        self.device = device
        self.params = P = plant(c)
        self.n = n = segments
        self.dim = dim = (len(P), n)
        self.step = 0
        self.total = c.get("total_steps", DEFAULT_STEPS)
        if self.total < DEFAULT_STEPS or 5 * n * n / self.total >= 0.5:
            raise ValueError("Increase the step count for stable explicit transport")

        def arr(x, typ=wp.float32):
            return wp.array(x, dtype=typ, device=device)

        self.P = arr(P)
        self.pairs = arr(neighbors(P), wp.int32)
        b, d, r = fields(c, P, n)
        self.model = [self.P, self.pairs, arr(b), arr(d), arr(r)]
        self.pressure = arr(np.zeros(dim) + c["water"] * 0.77)
        self.new = wp.empty_like(self.pressure)
        self.theta = arr(np.cumsum(b, axis=1))
        self.out = wp.empty_like(self.theta)
        self.grow = wp.zeros_like(self.theta)
        self.later = wp.zeros_like(self.theta)
        self.contact = wp.zeros_like(self.theta)
        self.pos = wp.zeros((len(P), n + 1), dtype=wp.vec2, device=device)

    def advance(self, t):
        if not 0.0 <= t <= 1.0:
            raise ValueError("Time must be in [0,1]")
        end = round(t * self.total)
        if end < self.step:
            raise ValueError("Growth is irreversible")
        while self.step < end:
            self.step += 1
            wp.launch(
                transport,
                self.dim,
                inputs=[
                    self.P,
                    self.pressure,
                    self.new,
                    self.grow,
                    self.later,
                    self.step / self.total,
                    float(self.c["water"]),
                    self.n,
                    1.0 / self.total,
                ],
                device=self.device,
            )
            self.pressure, self.new = self.new, self.pressure
        t = end / self.total
        age = t * min(1.0, self.c["water"] / 0.88)
        size = 0.39 + 0.47 * smooth(age / 0.56) + 0.14 * smooth((age - 0.36) / 0.64)
        center, rot = stem(self.c, age)
        for iteration in range(160):
            wp.launch(
                equilibrium,
                len(self.params),
                inputs=self.model
                + [
                    self.grow,
                    self.later,
                    self.theta,
                    self.out,
                    self.pos,
                    self.n,
                    float(size),
                    0.86 * float(rot[2, 2]),
                    float(self.c["stiffness"]),
                    self.contact,
                ],
                device=self.device,
            )
            self.out, self.theta = self.theta, self.out
            if (iteration + 1) % 16 == 0:
                residual = np.max(np.abs(self.theta.numpy() - self.out.numpy()))
                if residual < 1.0e-5:
                    break
        else:
            raise RuntimeError(f"Equilibrium failed at t={t} with update {residual} rad")
        data = dict(
            pressure=self.pressure,
            grow=self.grow,
            apex=self.later,
            angle=self.theta,
            rz=self.pos,
            contact=self.contact,
        )
        out = {k: v.numpy().copy() for k, v in data.items()}
        out.update(
            stem=center,
            rotation=rot,
            time=t,
            age=age,
            size=size,
            residual=residual,
        )
        return out

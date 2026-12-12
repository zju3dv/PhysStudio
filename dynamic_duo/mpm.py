"""Explicit 3-D Dynamic Duo MPM, following Li et al. (2024), §4.3–4.4.

One MPM instance represents a single material in SI units. Contact forces
come from the implicit solve, in newtons, at the penetration-free state.
The asynchronous MPM evolution always starts from the actual particle state.
The implicit solver owns the separate feasible and rendering positions.

Constitutive choices where the paper specifies only a material family:
quadratic volume energy plus Newtonian viscosity for a J-based liquid, or
Hencky elasticity with a constant-angle Drucker-Prager return for dry sand.
The optional enclosing box is stationary and uses unilateral grid contact.
"""
import math

import numpy as np
import warp as wp


@wp.struct
class _Particles:
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    C: wp.array(dtype=wp.mat33)
    F: wp.array(dtype=wp.mat33)
    J: wp.array(dtype=float)
    log_j: wp.array(dtype=float)
    stress: wp.array(dtype=wp.mat33)
    fn: wp.array(dtype=wp.vec3)
    ft: wp.array(dtype=wp.vec3)
    vb: wp.array(dtype=wp.vec3)
    count: wp.array(dtype=int)
    failures: wp.array(dtype=int)
    mass: float
    volume: float
    bulk: float
    viscosity: float
    sand: int
    mu: float
    lam: float
    alpha: float


@wp.struct
class _Grid:
    lower: wp.vec3
    shape: wp.vec3i
    dx: float
    gravity: wp.vec3
    friction: float
    inlet_z: float
    inlet_speed: wp.array(dtype=float)
    mass: wp.array(dtype=float)
    momentum: wp.array(dtype=wp.vec3)
    velocity: wp.array(dtype=wp.vec3)
    normal: wp.array(dtype=wp.vec3)
    tangent: wp.array(dtype=wp.vec3)
    basis: wp.array(dtype=wp.vec4)
    active: wp.array(dtype=int)
    size: wp.array(dtype=int)


@wp.func
def _weights(f: float):
    a, b, c = 1.5 - f, f - 1.0, f - 0.5
    return wp.vec3(0.5 * a * a, 0.75 - b * b, 0.5 * c * c)


@wp.func
def _stencil(g: _Grid, x: wp.vec3):
    u = (x - g.lower) / g.dx + wp.vec3(2.0)
    base = wp.vec3i(int(wp.floor(u[0] - 0.5)), int(wp.floor(u[1] - 0.5)), int(wp.floor(u[2] - 0.5)))
    return base, u - wp.vec3(base)


@wp.kernel(enable_backward=False)
def _p2g(s: _Particles, g: _Grid, dt: float):
    p = wp.tid()
    if p >= s.count[0]:
        return
    b, f = _stencil(g, s.x[p])
    if b[0] < 0 or b[1] < 0 or b[2] < 0 or b[0] + 2 >= g.shape[0] or b[1] + 2 >= g.shape[1] or b[2] + 2 >= g.shape[2]:
        wp.atomic_add(s.failures, 0, 1)
        return
    wx, wy, wz = _weights(f[0]), _weights(f[1]), _weights(f[2])
    C = s.C[p]
    tau = s.stress[p]
    if s.sand == 0:
        J = s.J[p]
        tau = J * (s.bulk * (J - 1.0) * wp.identity(n=3, dtype=float)
                   + s.viscosity * (C + wp.transpose(C)))
    # Eq. 9 with the internal impulse folded into the APIC affine term.
    affine = s.mass * g.dx * C - (4.0 * dt * s.volume / g.dx) * tau
    mv = s.mass * s.v[p]
    fn, ft, vb = s.fn[p], s.ft[p], s.vb[p]
    friction = wp.dot(ft, ft) > 0.0
    contact = wp.dot(fn, fn) > 0.0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = ((b[0] + i) * g.shape[1] + b[1] + j) * g.shape[2] + b[2] + k
                w = wx[i] * wy[j] * wz[k]
                d = wp.vec3(float(i), float(j), float(k)) - f
                m = w * s.mass
                if m > 0.0:
                    prev = wp.atomic_add(g.mass, node, m)
                    if prev == 0.0:
                        g.active[wp.atomic_add(g.size, 0, 1)] = node
                    wp.atomic_add(g.momentum, node, w * (mv + affine * d))
                    if contact:
                        wp.atomic_add(g.normal, node, w * fn)
                    if friction:
                        wp.atomic_add(g.tangent, node, w * ft)
                        wp.atomic_add(g.basis, node, w * wp.vec4(vb[0], vb[1], vb[2], 1.0))


@wp.kernel(enable_backward=False)
def _grid_update(g: _Grid, dt: float, stride: int):
    t = wp.tid()
    for idx in range(t, g.size[0], stride):
        i = g.active[idx]
        m = g.mass[i]
        fn = g.normal[i]
        vel = (g.momentum[i] + dt * fn) / m + dt * g.gravity
        # Eqs. 11–13. The grid friction force specifies the maximum impulse,
        # while its direction follows the *current* relative tangential slip.
        basis = g.basis[i]
        if basis[3] > 0.0 and wp.dot(fn, fn) > 0.0:
            normal = fn / wp.length(fn)
            rel = vel - wp.vec3(basis[0], basis[1], basis[2]) / basis[3]
            slip = rel - normal * wp.dot(normal, rel)
            speed = wp.length(slip)
            if speed > 1.0e-10:
                vel -= wp.min(1.0, wp.length(g.tangent[i]) * dt / (m * speed)) * slip
        # Padded outer walls. Deformable contacts are handled solely above.
        ijk = wp.vec3i(i / (g.shape[1] * g.shape[2]), (i / g.shape[2]) % g.shape[1], i % g.shape[2])
        for a in range(3):
            if (ijk[a] <= 2 and vel[a] < 0.0) or (ijk[a] >= g.shape[a] - 3 and vel[a] > 0.0):
                dv = wp.abs(vel[a])
                vel[a] = 0.0
                vel = wp.max(0.0, 1.0 - g.friction * dv / wp.max(wp.length(vel), 1.0e-12)) * vel
        if g.inlet_speed[0] > 0.0 and g.lower[2] + float(ijk[2] - 2) * g.dx >= g.inlet_z - 1.0e-6 * g.dx:
            vel = wp.vec3(0.0, 0.0, -g.inlet_speed[0])
        g.velocity[i] = vel
        # Every touched node is visited exactly once. Leave velocity for G2P.
        g.mass[i] = 0.0
        g.momentum[i] = wp.vec3(0.0)
        g.normal[i] = wp.vec3(0.0)
        g.tangent[i] = wp.vec3(0.0)
        g.basis[i] = wp.vec4(0.0)


@wp.func
def _sand_return(s: _Particles, p: int, trial: wp.mat33):
    # Hencky principal strains. Compression is negative. Project tension to
    # the cone apex and excess shear to the surface at fixed volumetric strain.
    u, sig, v = wp.mat33(0.0), wp.vec3(0.0), wp.mat33(0.0)
    wp.svd3(trial, u, sig, v)
    e = wp.vec3(wp.log(sig[0]), wp.log(sig[1]), wp.log(sig[2]))
    # Use the determinant of the trial matrix for the spherical strain.
    # Accumulating the float32 SVD's small volume error each substep would
    # spuriously expand a freely falling sand block even before impact.
    tr = wp.log(wp.determinant(trial))
    dev = e - ((e[0] + e[1] + e[2]) / 3.0) * wp.vec3(1.0)
    norm = wp.length(dev)
    excess = norm + (1.0 + 1.5 * s.lam / s.mu) * s.alpha * tr
    e = dev + (tr / 3.0) * wp.vec3(1.0)
    if tr > 0.0 or excess > 0.0:
        if tr >= 0.0:
            e = wp.vec3(0.0)
            tr = 0.0
        else:
            e -= (excess / norm) * dev
        stretches = wp.vec3(wp.exp(e[0]), wp.exp(e[1]), wp.exp(e[2]))
        projected = u * wp.diag(stretches) * wp.transpose(v)
        correction = wp.exp((tr - wp.log(wp.determinant(projected))) / 3.0)
        s.F[p] = correction * projected
    else:
        s.F[p] = trial
    s.stress[p] = u * wp.diag(2.0 * s.mu * e + s.lam * tr * wp.vec3(1.0)) * wp.transpose(u)


@wp.kernel(enable_backward=False)
def _g2p(s: _Particles, g: _Grid, dt: float):
    p = wp.tid()
    if p >= s.count[0]:
        return
    b, f = _stencil(g, s.x[p])
    if b[0] < 0 or b[1] < 0 or b[2] < 0 or b[0] + 2 >= g.shape[0] or b[1] + 2 >= g.shape[1] or b[2] + 2 >= g.shape[2]:
        return
    wx, wy, wz = _weights(f[0]), _weights(f[1]), _weights(f[2])
    vel = wp.vec3(0.0)
    C = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = ((b[0] + i) * g.shape[1] + b[1] + j) * g.shape[2] + b[2] + k
                w = wx[i] * wy[j] * wz[k]
                d = wp.vec3(float(i), float(j), float(k)) - f
                vi = w * g.velocity[node]
                vel += vi
                C += wp.outer(vi, d)
    C = (4.0 / g.dx) * C
    # Eq. 10. Store total volume separately from the projected elastic F.
    inc = wp.identity(n=3, dtype=float) + dt * C
    ratio = wp.determinant(inc)
    if ratio <= 0.0 or not wp.isfinite(ratio) or not wp.isfinite(vel):
        wp.atomic_add(s.failures, 1, 1)
        return
    s.v[p] = vel
    s.C[p] = C
    s.x[p] = s.x[p] + dt * vel
    if s.sand != 0:
        _sand_return(s, p, inc * s.F[p])
        s.log_j[p] += wp.log(ratio)
    else:
        # J-based material evolves by d(log J)/dt = div v.
        s.log_j[p] += dt * wp.trace(C)
    s.J[p] = wp.exp(s.log_j[p])


@wp.kernel(enable_backward=False)
def _set_contact(s: _Particles, indices: wp.array(dtype=int), fn: wp.array(dtype=wp.vec3),
                 ft: wp.array(dtype=wp.vec3), vb: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = indices[i]
    s.fn[p] = fn[i]
    s.ft[p] = ft[i]
    s.vb[p] = vb[i]


@wp.kernel(enable_backward=False)
def _max_speed(s: _Particles, max_v: wp.array(dtype=float)):
    p = wp.tid()
    wp.atomic_max(max_v, 0, wp.length(s.v[p]))


class MPM:
    """One homogeneous set of mass points, with append-only active prefix.

    Invoke add, select N, run implicit IPC with coupling_mass(N), then issue
    set_contact and advance(h, N). Contact is replaced by every set_contact
    including an empty call. Wall locations are rounded out to whole cells.
    """

    def __init__(self, material, capacity, dx, lower, upper, device="cuda:0", ppc=8,
                 density=None, bulk=None, viscosity=None, young=2e5, poisson=.25,
                 friction_angle=35., gravity=(0., 0., -9.81), wall_friction=0.,
                 use_graph=True, inlet_z=None, inlet_speed=0.):
        if material not in ("water", "honey", "sand"):
            raise ValueError("material must be water, honey or sand")
        if capacity <= 0 or dx <= 0 or ppc <= 0 or young <= 0 or not -1 < poisson < .5:
            raise ValueError("Invalid capacity, spacing or elastic parameters")
        self.device = wp.get_device(device)
        self.material, self.capacity, self.n = material, int(capacity), 0
        self.ppc, self.dx = ppc, dx
        self.volume = dx**3 / ppc
        self.radius = self.volume**(1.0 / 3.0)
        self.density = {"water": 1000., "honey": 1400., "sand": 1600.}[material] if density is None else density
        self.mass = self.density * self.volume
        self.bulk = (2e5 if material == "honey" else 4e5) if bulk is None else bulk
        self.viscosity = (25. if material == "honey" else 0.) if viscosity is None else viscosity
        if self.density <= 0 or self.bulk <= 0 or self.viscosity < 0 or wall_friction < 0 or not 0 <= friction_angle < 90:
            raise ValueError("Invalid material or boundary conditions")
        self.lower = np.asarray(lower, dtype=float)
        cells = np.ceil((np.asarray(upper) - self.lower) / dx - 1e-9).astype(int)
        if cells.shape != (3,) or cells.min() < 2:
            raise ValueError("Provide 3D bounds enclosing at least two cells per axis")
        self.upper = self.lower + cells * dx
        self.shape = tuple(map(int, cells + 5))
        size = math.prod(self.shape)
        if size >= 2**31:
            raise ValueError("Grid exceeds int32 indexing")
        s, g = _Particles(), _Grid()
        self._s, self._g = s, g
        s.mass, s.volume, s.bulk, s.viscosity = self.mass, self.volume, self.bulk, self.viscosity
        s.mu = young / (2 * (1 + poisson))
        s.lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
        sine = math.sin(math.radians(friction_angle))
        s.alpha = math.sqrt(2 / 3) * 2 * sine / (3 - sine)
        s.sand = int(material == "sand")
        self.sound_speed = math.sqrt((s.lam + 2 * s.mu if s.sand else self.bulk) / self.density)
        g.lower, g.shape = wp.vec3(*self.lower), wp.vec3i(*self.shape)
        g.dx, g.gravity, g.friction = dx, wp.vec3(*gravity), wall_friction
        self.use_graph = use_graph and self.device.is_cuda
        self._graphs = {}
        with wp.ScopedDevice(self.device):
            self.x0, self.v0 = (wp.zeros(capacity, dtype=wp.vec3) for _ in range(2))
            s.count = wp.zeros(1, dtype=int)
            s.failures = wp.zeros(2, dtype=int)
            self._max_v = wp.zeros(1, dtype=float)
            for name in ("x", "v", "fn", "ft", "vb"):
                setattr(s, name, wp.zeros(capacity, dtype=wp.vec3))
            s.C = wp.zeros(capacity, dtype=wp.mat33)
            s.F = wp.full(capacity, value=wp.mat33(np.eye(3, dtype="f").flatten().tolist()), dtype=wp.mat33)
            s.J = wp.ones(capacity, dtype=float)
            s.log_j = wp.zeros(capacity, dtype=float)
            s.stress = wp.zeros(capacity, dtype=wp.mat33)
            for name in ("x", "v", "C", "F", "J", "fn", "ft", "vb"):
                setattr(self, name, getattr(s, name))
            g.inlet_z = float(inlet_z) if inlet_z is not None else 0.
            if inlet_speed < 0:
                raise ValueError("inlet_speed is the magnitude of the downward flow")
            g.inlet_speed = wp.full(1, value=float(inlet_speed) if inlet_z is not None else 0., dtype=float)
            g.mass = wp.zeros(size, dtype=float)
            for name in ("normal", "tangent", "velocity", "momentum"):
                setattr(g, name, wp.zeros(size, dtype=wp.vec3))
            g.basis = wp.zeros(size, dtype=wp.vec4)
            g.active = wp.empty(min(27 * capacity, size), dtype=int)
            g.size = wp.zeros(1, dtype=int)

    def add(self, x, v=(0., 0., 0.)):
        x = np.ascontiguousarray(x, dtype="f").reshape(-1, 3)
        v = np.ascontiguousarray(np.broadcast_to(v, x.shape), dtype="f")
        if self.n + len(x) > self.capacity:
            raise ValueError("Particle capacity exceeded")
        if not np.all(np.isfinite(v)) or not np.all((x >= self.lower - 1e-7) & (x <= self.upper + 1e-7)):
            raise ValueError("Particle must start inside the grid and have finite velocity")
        start = self.n
        if len(x):
            for data, dst in ((x, self.x), (v, self.v)):
                wp.copy(dst, wp.array(data, dtype=wp.vec3, device=self.device), dest_offset=start, count=len(x))
            self.n += len(x)
            self._s.count.fill_(self.n)
        return slice(start, self.n)

    def stop_inlet(self):
        """Release the inlet velocity condition without invalidating graph capture."""
        self._g.inlet_speed.zero_()

    def clear_contact(self):
        for a in (self.fn, self.ft, self.vb):
            a.zero_()

    def set_contact(self, fn=None, ft=None, vb=None, indices=None):
        """Replace all contact data. Optional sparse indices must be unique."""
        self.clear_contact()
        if fn is None or len(fn) == 0:
            return
        n = self.n if indices is None else len(indices)
        fields = []
        for a in (fn, ft, vb):
            data = np.zeros((n, 3), dtype="f") if a is None else np.ascontiguousarray(a, dtype="f")
            if data.shape != (n, 3) or not np.isfinite(data).all():
                raise ValueError("Expected finite contact arrays of shape (n, 3)")
            fields.append(wp.array(data, dtype=wp.vec3, device=self.device))
        if indices is None:
            for src, dst in zip(fields, (self.fn, self.ft, self.vb)):
                wp.copy(dst, src, count=n)
        else:
            ids = np.ascontiguousarray(indices, dtype=np.int32)
            if ids.shape != (n,) or n == 0 or ids.min() < 0 or ids.max() >= self.n or len(np.unique(ids)) != n:
                raise ValueError("Contact indices must be unique and active")
            wp.launch(_set_contact, n, inputs=[self._s, wp.array(ids, dtype=int, device=self.device), *fields],
                      device=self.device)

    def substeps(self, h, dt_max=None):
        """One synchronized max reduction per outer step, outside graph replay."""
        self._max_v.zero_()
        if self.n:
            wp.launch(_max_speed, self.n, inputs=[self._s, self._max_v], device=self.device)
        speed = float(self._max_v.numpy()[0])
        dt = .35 * self.dx / (self.sound_speed + speed)
        if self.viscosity:
            dt = min(dt, .10 * self.density * self.dx**2 / self.viscosity)
        if dt_max is not None:
            dt = min(dt, dt_max)
        return max(1, math.ceil(h / dt - 1e-10))

    def coupling_mass(self, N):
        return self.mass * (2 * N) / (N + 1)

    def _step(self, dim, dt):
        s, g = self._s, self._g
        grid_dim = min(g.mass.size, max(4096, dim))
        g.size.zero_()
        wp.launch(_p2g, dim, inputs=[s, g, dt], device=self.device)
        wp.launch(_grid_update, grid_dim, inputs=[g, dt, grid_dim], device=self.device)
        wp.launch(_g2p, dim, inputs=[s, g, dt], device=self.device)

    def advance(self, h, N=None):
        """Consume the current load for exactly N symplectic Euler substeps."""
        if N is None:
            N = self.substeps(h)
        if h <= 0 or N < 1 or int(N) != N:
            raise ValueError("Require positive h and integer N ≥ 1")
        if self.n == 0:
            return
        wp.copy(self.x0, self.x, count=self.n)
        wp.copy(self.v0, self.v, count=self.n)
        dt = float(h / N)
        if self.use_graph:
            dim = min(self.capacity, (self.n + 16383) // 16384 * 16384)
            batch = math.gcd(20, int(N))
            key = (dim, dt, batch)
            if key not in self._graphs:
                with wp.ScopedCapture(device=self.device) as capture:
                    for _ in range(batch):
                        self._step(dim, dt)
                if len(self._graphs) >= 12:
                    self._graphs.pop(next(iter(self._graphs)))
                self._graphs[key] = capture.graph
            for _ in range(int(N) // batch):
                wp.capture_launch(self._graphs[key])
        else:
            for _ in range(int(N)):
                self._step(self.n, dt)

    def diagnostics(self):
        """Read back the active prefix. A failure counter invalidates the run."""
        escaped, inverted = map(int, self._s.failures.numpy())
        x, v, J = (a.numpy()[:self.n].astype(float) for a in (self.x, self.v, self.J))
        return dict(n=self.n, total_mass=self.n * self.mass, volume=float(J.sum() * self.volume),
                    finite=bool(np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(J).all()),
                    escapes=escaped, inversions=inverted, momentum=(v.sum(axis=0) * self.mass).tolist(),
                    kinetic_energy=float(.5 * self.mass * np.sum(v * v)),
                    max_speed=float(np.linalg.norm(v, axis=1).max(initial=0.)),
                    min_J=float(J.min()) if self.n else None, max_J=float(J.max()) if self.n else None)

"""Static obstacle projection and geometric tracer safeguards on a periodic MAC grid.

Let P be the background periodic projection and S scatter one unknown onto
each fluid/solid face. The constrained projection is
  P - P S (S^T P S)^+ S^T P .
Only two periodic projections and one dense boundary matvec are needed per stage.
"""
import math
from pathlib import Path
import numpy as np
import torch
import warp as wp
from .flow import as_wp, velocity

wp.set_module_options({"enable_backward": False})


def vec(t):
    return wp.from_torch(t, dtype=wp.vec3)


def i32(t):
    return wp.from_torch(t, dtype=wp.int32)


@wp.struct
class Body:
    shape: int
    center: wp.vec3
    radius: float
    width: float
    spacing: float
    margin: float
    origin: wp.vec3


def load_mesh(path, center, width, pitch):
    with np.load(path) as data:
        v, n, f = (data[k].copy() for k in ("xyz", "normals", "faces"))
    a = math.radians(pitch)
    rot = np.asarray(
        [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]], dtype="f"
    )
    pos = np.ascontiguousarray(width * (v @ rot.T) + np.asarray(center, dtype="f"))
    return dict(xyz=pos, normals=np.ascontiguousarray(n @ rot.T), faces=np.ascontiguousarray(f))


class Surface:
    def __init__(self, payload):
        self.x, self.n = [
            torch.as_tensor(payload[k], device="cuda", dtype=torch.float32).contiguous()
            for k in ("xyz", "normals")
        ]
        self.t = (
            torch.as_tensor(payload["faces"], device="cuda", dtype=torch.int32)
            .reshape(-1)
            .contiguous()
        )
        self.mesh = wp.Mesh(points=vec(self.x), indices=i32(self.t))
        self.id = self.mesh.id


@wp.kernel
def build_distance(mesh: wp.uint64, b: Body, field: wp.array3d(dtype=float), band: float):
    i, j, k = wp.tid()
    p = b.origin + wp.vec3(float(i), float(j), float(k)) * b.spacing
    q = wp.mesh_query_point_sign_normal(mesh, p, band, 0.001)
    d = band
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        d = wp.length(cp - p) * q.sign
    else:
        # Positions far outside the narrow band only need a sign.
        ray = wp.mesh_query_ray(mesh, p, wp.vec3(1.0, 0.0, 0.0), 2.0 * b.width)
        if ray.result and ray.sign < 0.0:
            d = -band
    field[i, j, k] = d


@wp.func
def phi(x: wp.vec3, b: Body, grid: wp.array3d(dtype=float)):
    if b.shape == 0:
        return wp.length(x - b.center) - b.radius
    p = (x - b.origin) / b.spacing
    if (
        p[0] < 0.0
        or p[1] < 0.0
        or p[2] < 0.0
        or p[0] >= float(grid.shape[0] - 1)
        or p[1] >= float(grid.shape[1] - 1)
        or p[2] >= float(grid.shape[2] - 1)
    ):
        return b.width
    q = wp.vec3i(p)
    t = p - wp.vec3(q)
    i, j, k = q[0], q[1], q[2]
    return wp.lerp(
        wp.lerp(
            wp.lerp(grid[i, j, k], grid[i, j, k + 1], t[2]),
            wp.lerp(grid[i, j + 1, k], grid[i, j + 1, k + 1], t[2]),
            t[1],
        ),
        wp.lerp(
            wp.lerp(grid[i + 1, j, k], grid[i + 1, j, k + 1], t[2]),
            wp.lerp(grid[i + 1, j + 1, k], grid[i + 1, j + 1, k + 1], t[2]),
            t[1],
        ),
        t[0],
    )


@wp.kernel
def centers_inside(b: Body, sdf: wp.array3d(dtype=float), cell: wp.array3d(dtype=float), h: float):
    i, j, k = wp.tid()
    size = wp.vec3(float(cell.shape[0]), float(cell.shape[1]), float(cell.shape[2]))
    p = (wp.vec3(float(i), float(j), float(k)) + wp.vec3(0.5) - 0.5 * size) * h
    if phi(p, b, sdf) < 0.0:
        cell[i, j, k] = 1.0


@wp.kernel
def advect(
    u: wp.array4d(dtype=float),
    un: wp.array4d(dtype=float),
    x: wp.array(dtype=wp.vec3),
    b: Body,
    sdf: wp.array3d(dtype=float),
    h: float,
    dt: float,
    counts: wp.array(dtype=int),
):
    i = wp.tid()
    p = x[i]
    a = velocity(u, p, h)
    next_v = velocity(un, p + dt * a, h)
    r = p + 0.5 * dt * (a + next_v)
    dist = phi(r, b, sdf)
    if dist < b.margin:
        wp.atomic_add(counts, 0, 1)
        for it in range(3):
            if dist >= b.margin:
                break
            normal = r - b.center
            if b.shape != 0:
                normal = wp.vec3(0.0)
                for c in range(3):
                    offs = wp.vec3(0.0)
                    offs[c] = 0.5 * b.spacing
                    normal[c] = phi(r + offs, b, sdf) - phi(r - offs, b, sdf)
            r += wp.normalize(normal) * (b.margin - dist + 0.002 * h)
            dist = phi(r, b, sdf)
        if dist < 0.8 * b.margin:
            wp.atomic_add(counts, 1, 1)
            r = p
    x[i] = r


@wp.kernel
def measure_points(
    x: wp.array(dtype=wp.vec3), b: Body, sdf: wp.array3d(dtype=float), dist: wp.array(dtype=float)
):
    i = wp.tid()
    dist[i] = phi(x[i], b, sdf)


@wp.func
def green_at(g: wp.array3d(dtype=wp.float64), q: wp.vec3i):
    return g[
        (q[0] + g.shape[0]) % g.shape[0],
        (q[1] + g.shape[1]) % g.shape[1],
        (q[2] + g.shape[2]) % g.shape[2],
    ]


@wp.kernel
def assemble(
    g: wp.array3d(dtype=wp.float64),
    faces: wp.array2d(dtype=int),
    normal: wp.array(dtype=wp.float64),
    a: wp.array2d(dtype=wp.float64),
    jitter: wp.float64,
):
    i, j = wp.tid()
    if j > i:
        return
    # Low faces reference the current cell and its left neighbor.
    delta = wp.vec3i(
        faces[i, 1] - faces[j, 1], faces[i, 2] - faces[j, 2], faces[i, 3] - faces[j, 3]
    )
    e = wp.vec3i(0)
    f = wp.vec3i(0)
    e[faces[i, 0]] = 1
    f[faces[j, 0]] = 1
    kernel = (
        green_at(g, delta)
        - green_at(g, delta - e)
        - green_at(g, delta + f)
        + green_at(g, delta - e + f)
    )
    v = normal[i] * normal[j] - kernel
    if i == j:
        v += wp.float64(1.0) + jitter
    a[i, j] = v
    a[j, i] = v


class Obstacle:
    def __init__(self, mac, study, mesh_data=None):
        h = mac.q.h
        shape = mac.shape
        self.mac = mac
        self.sdf = torch.empty((2, 2, 2), device="cuda")
        b = Body()
        b.shape = int(study.scene == "suzanne")
        center = study.ox, study.oy, study.oz
        b.center = wp.vec3(*center)
        b.radius = study.size * 0.5
        b.width = study.size
        b.spacing = h / study.detail
        b.margin = h * study.skin
        self.surface = None
        if b.shape:
            self.surface = Surface(mesh_data)
            minp, maxp = (op(mesh_data["xyz"], axis=0) for op in (np.min, np.max))
            pad = 4.0 * h
            lo = minp - pad
            cells = np.ceil((maxp + pad - lo) / b.spacing).astype(int) + 1
            if np.prod(cells) > 64000000:
                raise ValueError("SDF budget exceeded, reduce detail or obstacle size")
            b.origin = wp.vec3(*lo.tolist())
            self.sdf = torch.empty(tuple(map(int, cells)), device="cuda")
            wp.launch(
                build_distance, self.sdf.shape, [self.surface.id, b, as_wp(self.sdf), 3.5 * h]
            )
            print(
                "Mesh distance field",
                list(self.sdf.shape),
                float(self.sdf.min()),
                float(self.sdf.max()),
                flush=True,
            )
        self.b = b
        cell = torch.zeros(shape, device="cuda")
        wp.launch(centers_inside, shape, [b, as_wp(self.sdf), as_wp(cell), h])
        low = torch.stack([cell.roll(1, k) for k in range(3)])
        sign = cell[None] - low
        self.cells = cell.bool()
        self.blocked = (low + cell[None]) > 0.0
        self.indices = torch.nonzero(sign.flatten(), as_tuple=True)[0]
        size = len(self.indices)
        self.touches = torch.zeros(2, dtype=torch.int32, device="cuda")
        self.solid_volume = h**3 * self.cells.sum().item()
        print("Obstacle faces", size, "volume", self.solid_volume, flush=True)
        if not 50 < size < 18000:
            raise ValueError(f"Unexpected boundary size {size}")
        coords = (
            torch.stack(torch.unravel_index(self.indices, sign.shape), dim=1).int().contiguous()
        )
        unit = sign.flatten()[self.indices].double() / math.sqrt(size)
        # Green's function of -D G on the periodic cell lattice.
        w = [
            4
            * torch.sin(
                torch.arange(n if d < 2 else n // 2 + 1, device="cuda", dtype=torch.float64)
                * (math.pi / n)
            ).square()
            for d, n in enumerate(shape)
        ]
        symbol = w[0][:, None, None] + w[1][None, :, None] + w[2][None, None, :]
        symbol[0, 0, 0] = 1.0
        inv = symbol.reciprocal()
        inv[0, 0, 0] = 0.0
        g = torch.fft.irfftn(inv.to(torch.complex128), s=shape).contiguous()
        a = torch.empty((size, size), device="cuda", dtype=torch.float64)
        # The signed boundary normal spans a pressure gauge. Lift it with
        # nn^T. A small ridge also handles extra gauges of tiny voxel islands.
        wp.launch(
            assemble,
            a.shape,
            [
                wp.from_torch(g),
                i32(coords),
                wp.from_torch(unit),
                wp.from_torch(a),
                wp.float64(2.0e-7),
            ],
        )
        factor = torch.linalg.cholesky(a)
        inv = torch.cholesky_inverse(factor)
        # A second application removes the ridge on resolved eigenvalues
        # while cancelling large null-space components on disconnected cells.
        if float(inv.diagonal().max()) > 500.0:
            print("Deflating extra grid components", flush=True)
            inv = inv - (2.0e-7) * (inv @ inv)
        self.solver = inv.float().contiguous()
        print(
            "Boundary inverse",
            size,
            "peak diagonal",
            float(self.solver.diagonal().max()),
            flush=True,
        )

    def project(self, u):
        u.masked_fill_(self.blocked, 0.0)
        self.mac.project(u)
        raw = u.reshape(-1)
        correction = self.solver @ raw[self.indices]
        raw.index_add_(0, self.indices, correction, alpha=-1.0)
        self.mac.project(u)
        u.masked_fill_(self.blocked, 0.0)

    def trace(self, u, un, x, dt):
        wp.launch(
            advect,
            len(x),
            [
                as_wp(u),
                as_wp(un),
                vec(x),
                self.b,
                as_wp(self.sdf),
                self.mac.q.h,
                dt,
                i32(self.touches),
            ],
        )

    def distance(self, x):
        d = x.new_empty(len(x))
        wp.launch(measure_points, len(x), [vec(x), self.b, as_wp(self.sdf), wp.from_torch(d)])
        return d

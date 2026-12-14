"""A translucent 3DGS compositor with a fixed integrated cross section per tracer.

gsplat supplies perspective EWA projection, binning and front-to-back depth
sorting. The Warp pass integrates Beer transmittance for very low opacities.
The two off-axis shadow grids are independent of the viewing camera.
"""
from math import cos, sin, radians, pi
import gsplat
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

wp.set_module_options({"enable_backward": False})


def frame_of(vector):
    z = np.array(vector, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z], dtype="f")


def camera(w, h, az, el, span, dist):
    a, b = radians(az), radians(el)
    forward = [sin(a) * cos(b), sin(b), cos(a) * cos(b)]
    m = np.eye(4, dtype="f")
    m[:3, :3] = frame_of(forward) * np.array([[1], [-1], [-1]])
    m[2, 3] = dist
    f = h * dist / span
    K = np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]], dtype="f")
    return torch.tensor(m[None], device="cuda"), torch.tensor(K[None], device="cuda")


def lin(value):
    return ((value + 0.055) / 1.055) ** 2.4


def display(linear):
    return torch.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear.clamp_min(0.0) ** (1.0 / 2.4) - 0.055
    )


@wp.kernel
def deposit(coords: wp.array(dtype=wp.vec3), grid: wp.array3d(dtype=float), weight: float):
    t = wp.tid()
    v = coords[t]
    base = wp.vec3i(v)
    f = v - wp.vec3(base)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                s = (
                    (1.0 - wp.abs(float(i) - f[0]))
                    * (1.0 - wp.abs(float(j) - f[1]))
                    * (1.0 - wp.abs(float(k) - f[2]))
                )
                wp.atomic_add(grid, base[2] + k, base[1] + j, base[0] + i, s * weight)


def light_depth(xyz, direction, mass, n=208, box=2.2):
    # Positive Z points away from the key light. Map world space to
    # this basis and integrate the light-space optical depth along Z.
    R = torch.tensor(frame_of(direction), device=xyz.device)
    grid = xyz.new_zeros((n, n, n))
    pts = (xyz @ R.T) * (n / box) + (n - 1) * 0.5
    pts.clamp_(0.01, n - 1.01)
    wp.launch(
        deposit,
        len(xyz),
        [wp.from_torch(pts, dtype=wp.vec3), wp.from_torch(grid), mass * (n / box) ** 2],
    )
    # A compact separable source filter also suppresses voxel aliasing.
    S = F.avg_pool3d(grid[None, None], 3, 1, 1)[0, 0]
    S = torch.cumsum(S, 0) - 0.5 * S
    p = (pts * (2.0 / (n - 1)) - 1.0).view(1, 1, 1, -1, 3)
    return F.grid_sample(S[None, None], p, align_corners=True).view(-1)


def rgb(x):
    return torch.tensor(x, device="cuda", dtype=torch.float32)


def shade(x, mass, light, mode, speed):
    if mode == "speed":
        # Five knots in display space, with velocity in simulation units.
        ramp = rgb(
            [
                [0.08, 0.05, 0.1],
                [0.42, 0.09, 0.17],
                [0.87, 0.29, 0.06],
                [1.0, 0.64, 0.09],
                [1.0, 0.98, 0.73],
            ]
        )
        z = (speed / 1.34).clamp(0, 0.999999) * 4
        j = z.long()
        return lin(torch.lerp(ramp[j], ramp[j + 1], (z - j)[:, None]))
    top = torch.arange(len(x), device="cuda") % 2 == 1
    key = torch.exp(-light * light_depth(x, (0.55, -0.79, 0.38), mass))[:, None]
    rim = torch.exp(-light * light_depth(x, (-0.78, -0.18, 0.70), mass))[:, None]
    base = rgb([[0.032, 0.012, 0.0017], [0.030, 0.005, 0.049]])
    warm = rgb([[0.59, 0.175, 0.009], [0.664, 0.047, 0.14]])
    cool = rgb([[0.16, 0.064, 0.004], [0.069, 0.025, 0.243]])
    i = top.long()
    return (base[i] + warm[i] * key + cool[i] * rim).contiguous()


@wp.kernel
def composite(
    offsets: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    mu: wp.array(dtype=wp.vec2),
    conic: wp.array(dtype=wp.vec3),
    tau: wp.array(dtype=float),
    color: wp.array(dtype=wp.vec3),
    width: int,
    height: int,
    block: int,
    ntx: int,
    output: wp.array2d(dtype=wp.vec4),
):
    idx = wp.tid()
    tile = idx / (block * block)
    lane = idx % (block * block)
    x = (tile % ntx) * block + lane % block
    y = (tile / ntx) * block + lane / block
    if x >= width or y >= height:
        return
    begin = offsets[tile]
    end = offsets[tile + 1]
    pixel = wp.vec2(float(x) + 0.5, float(y) + 0.5)
    value = wp.vec3(0.0)
    alpha = float(0.0)
    for k in range(begin, end):
        j = ids[k]
        d = mu[j] - pixel
        c = conic[j]
        e = 0.5 * (c[0] * d[0] * d[0] + c[2] * d[1] * d[1]) + c[1] * d[0] * d[1]
        if e < 8.0:
            power = tau[j] * wp.exp(-e)
            # Use the series for 1-exp(-x) near zero to avoid cancellation.
            a = power * (1.0 - power * (0.5 - power * (1.0 / 6.0)))
            if power > 0.03:
                a = 1.0 - wp.exp(-power)
            fragment = (1.0 - alpha) * a
            value += fragment * color[j]
            alpha += fragment
            if alpha > 0.99997:
                break
    output[y, x] = wp.vec4(value[0], value[1], value[2], alpha)


def raster(xyz, colors, sigma, mass, view, K, w, h, native=False):
    scales = sigma[:, None].expand(-1, 3).contiguous()
    q = xyz.new_zeros((len(xyz), 4))
    q[:, 0] = 1.0
    tau = mass / (2 * pi * sigma.square())
    eps = 0.24
    if native:
        C, A, _ = gsplat.rasterization(
            xyz,
            q,
            scales,
            -torch.expm1(-tau),
            colors,
            view,
            K,
            w,
            h,
            packed=False,
            eps2d=eps,
            rasterize_mode="antialiased",
        )
        return torch.cat((C[0], A[0]), dim=-1)
    rad, mu, z, Q, aa = gsplat.fully_fused_projection(
        xyz,
        None,
        q,
        scales,
        view,
        K,
        w,
        h,
        eps2d=eps,
        calc_compensations=True,
        opacities=None,
        packed=False,
    )
    # Include the full four-sigma support, even for faint splats.
    rad = torch.ceil(rad.float() * (4.0 / 3.33)).int()
    tile = 8
    tx = (w + tile - 1) // tile
    ty = (h + tile - 1) // tile
    _, ikey, ids = gsplat.isect_tiles(mu, rad, z, tile, tx, ty)
    off = gsplat.isect_offset_encode(ikey, 1, tx, ty).flatten()
    off = torch.cat((off, off.new_full((1,), len(ids))))
    weight = (tau * aa[0]).contiguous()
    RGBA = xyz.new_empty((h, w, 4))
    wp.launch(
        composite,
        tx * ty * tile * tile,
        [
            wp.from_torch(off, dtype=wp.int32),
            wp.from_torch(ids, dtype=wp.int32),
            wp.from_torch(mu[0], dtype=wp.vec2),
            wp.from_torch(Q[0], dtype=wp.vec3),
            wp.from_torch(weight),
            wp.from_torch(colors, dtype=wp.vec3),
            w,
            h,
            tile,
            tx,
            wp.from_torch(RGBA, dtype=wp.vec4),
        ],
    )
    return RGBA


def develop(rgba, background):
    alpha = rgba[:, :, 3:4]
    # A soft display-space matte preserves saturation at low coverage.
    foreground = display(rgba[:, :, :3] / alpha.clamp_min(1.0e-7))
    rgb = foreground * alpha + (1 - alpha) * background
    return torch.round(rgb.clamp(0, 1) * 255).byte().cpu().numpy()

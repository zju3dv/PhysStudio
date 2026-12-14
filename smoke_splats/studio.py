"""Studio lighting, camera-depth occlusion and faint-splat integration for plume studies."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from math import pi, sin, cos, radians
import argparse
import json
import time

import gsplat
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import warp as wp

from .boundary import Surface, vec, i32
from . import register_take
from .flow import initialize, as_wp
from .optics import rgb, frame_of, deposit, display
from .simulate import provenance, write_json

wp.set_module_options({"enable_backward": False})


@dataclass
class Lens:
    width: int = 960
    height: int = 1080
    angle: float = -26.0
    arc: float = 54.0
    elevation: float = 7.0
    tilt: float = -10.0
    span: float = 2.18
    focus: float = -0.12
    rise: float = 0.19
    zoom: float = 0.92
    framing: float = 1.0
    follow: float = 1.0
    offset: float = 0.0
    drift: float = 0.0
    distance: float = 4.8
    radius: float = 0.004
    diffusion: float = 0.0018
    extinction: float = 5.2
    shadow: float = 0.88
    light_res: int = 192
    gain: float = 1.0
    matte: float = 0.64
    ss: int = 1


def defaults(scene):
    if scene == "sphere":
        return Lens()
    return Lens(
        angle=30.0,
        arc=-66.0,
        elevation=5.0,
        tilt=-13.0,
        span=2.06,
        focus=-0.30,
        rise=0.25,
        zoom=0.86,
        extinction=12.0,
        radius=0.0048,
        diffusion=0.0025,
        gain=1.10,
        shadow=0.94,
    )


@wp.struct
class View:
    origin: wp.vec3
    right: wp.vec3
    down: wp.vec3
    forward: wp.vec3
    focal: float
    ortho: float
    center: wp.vec3
    radius: float
    is_mesh: int


@wp.kernel
def hit_surface(
    v: View,
    mesh: wp.uint64,
    normals: wp.array(dtype=wp.vec3),
    tri: wp.array(dtype=int),
    depth: wp.array2d(dtype=float),
    pos: wp.array2d(dtype=wp.vec3),
    normal: wp.array2d(dtype=wp.vec3),
):
    j, i = wp.tid()
    xx = float(i) + 0.5 - 0.5 * float(depth.shape[1])
    yy = float(j) + 0.5 - 0.5 * float(depth.shape[0])
    offset = xx * v.right + yy * v.down
    origin = v.origin
    ray = v.forward
    if v.ortho > 0.0:
        origin += offset * v.ortho
    else:
        ray = wp.normalize(ray + offset / v.focal)
    t = float(0.0)
    n = wp.vec3(0.0)
    c = origin - v.center
    k = wp.dot(c, ray)
    d2 = k * k - wp.dot(c, c) + v.radius * v.radius
    if d2 > 0.0 and k < 0.0:
        if v.is_mesh == 0:
            t = -k - wp.sqrt(d2)
            n = wp.normalize(c + t * ray)
        else:
            hit = wp.mesh_query_ray(mesh, origin, ray, 16.0)
            if hit.result:
                t = hit.t
                f = 3 * hit.face
                a = normals[tri[f]]
                b = normals[tri[f + 1]]
                d = normals[tri[f + 2]]
                n = wp.normalize(hit.u * a + hit.v * b + (1.0 - hit.u - hit.v) * d)
    if t > 0.0:
        depth[j, i] = t * wp.dot(v.forward, ray)
        pos[j, i] = origin + t * ray
        normal[j, i] = n
    else:
        depth[j, i] = 100.0
        pos[j, i] = wp.vec3(0.0)
        normal[j, i] = wp.vec3(0.0)


class Geometry:
    def __init__(self, src, s):
        self.s = s
        self.center = np.array([s["ox"], s["oy"], s["oz"]], dtype="f")
        self.sphere = s["scene"] == "sphere"
        if self.sphere:
            self.mesh = 0
            self.normals = torch.zeros((1, 3), device="cuda")
            self.tri = torch.zeros(3, device="cuda", dtype=torch.int32)
            self.radius = s["size"] * 0.5
        else:
            with np.load(src / "surface.npz") as payload:
                self.surface = Surface(payload)
            self.mesh = self.surface.id
            self.normals = self.surface.n
            self.tri = self.surface.t
            self.radius = s["size"] * 0.87

    def hits(self, w, h, origin, basis, focal=1.0, ortho=0.0):
        v = View()
        v.origin = wp.vec3(*origin.tolist())
        v.right = wp.vec3(*basis[0].tolist())
        v.down = wp.vec3(*basis[1].tolist())
        v.forward = wp.vec3(*basis[2].tolist())
        v.focal = focal
        v.ortho = ortho
        v.center = wp.vec3(*self.center.tolist())
        v.radius = self.radius
        v.is_mesh = int(not self.sphere)
        depth = torch.empty((h, w), device="cuda")
        pos = torch.empty((h, w, 3), device="cuda")
        normal = torch.empty_like(pos)
        wp.launch(
            hit_surface,
            (h, w),
            [v, self.mesh, vec(self.normals), i32(self.tri), as_wp(depth), vec(pos), vec(normal)],
        )
        return depth, pos, normal


def viewpoint(lens, geom, progress):
    g = progress**2 * (3.0 - 2.0 * progress)
    az = lens.angle + lens.arc * g
    el = lens.elevation + lens.tilt * g
    a, b = radians(az), radians(el)
    forward = [sin(a) * cos(b), sin(b), cos(a) * cos(b)]
    basis = frame_of(forward) * np.array([[1], [-1], [-1]], dtype="f")
    center = np.array([0.0, lens.focus + lens.rise * g**lens.follow, 0.0], dtype="f")
    center += (lens.offset + lens.drift * g) * basis[0]
    ori = center - basis[2] * lens.distance
    w = lens.ss * lens.width
    h = lens.ss * lens.height
    span = lens.span * (lens.zoom + (1 - lens.zoom) * g**lens.framing)
    f = h * lens.distance / span
    extr = np.eye(4, dtype="f")
    extr[:3, :3] = basis
    extr[:3, 3] = -basis @ ori
    K = rgb([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    dep, pos, normal = geom.hits(w, h, ori, basis, f)
    return (
        rgb(extr[None]),
        K[None],
        rgb(ori),
        dep,
        pos,
        normal,
        dict(az=az, el=el, span=span, focus_y=float(center[1])),
    )


class Lamp:
    """Orthographic visibility of the solid and filtered smoke optical depth."""

    def __init__(self, geom, direction, n, softness):
        self.n = n
        self.box = 2.56
        basis = frame_of(direction)
        self.basis = rgb(basis)
        self.to_light = -self.basis[2]
        self.soft = softness
        depth, _, _ = geom.hits(n, n, -basis[2] * (0.5 * self.box), basis, ortho=self.box / n)
        d = depth / self.box * n - 0.5
        z = torch.arange(n, dtype=torch.float32, device="cuda")[:, None, None]
        block = (z > d[None] + 0.8).float()
        self.block = F.avg_pool3d(
            block[None, None], (3, softness, softness), 1, (1, softness // 2, softness // 2)
        )[0, 0]

    def evaluate(self, points, mass, alpha, x):
        n = self.n
        p = (points @ self.basis.T) * (n / self.box) + (n - 1) * 0.5
        p.clamp_(0.01, n - 1.01)
        grid = points.new_zeros((n, n, n))
        wp.launch(deposit, len(points), [vec(p), as_wp(grid), mass * (n / self.box) ** 2])
        blur = F.avg_pool3d(grid[None, None], 3, 1, 1)[0, 0]
        depth = torch.cumsum(blur, 0) - 0.5 * blur
        coords = (p * (2.0 / (n - 1)) - 1.0).view(1, 1, 1, -1, 3)
        sample = F.grid_sample(depth[None, None], coords, align_corners=True).view(-1)
        solid = F.grid_sample(self.block[None, None], coords, align_corners=True).view(-1)
        trans = torch.exp(-alpha * sample) * (1.0 - 0.88 * solid)
        other = (x @ self.basis.T) * (2 * n / (self.box * (n - 1)))
        occ = F.grid_sample(
            depth[None, None], other.reshape(1, 1, 1, -1, 3), align_corners=True
        ).view(-1)
        self_occ = F.grid_sample(
            self.block[None, None], other.reshape(1, 1, 1, -1, 3), align_corners=True
        ).view(-1)
        return trans[:, None], (torch.exp(-alpha * 0.55 * occ) * (1.0 - 0.66 * self_occ))[:, None]


def saturate(x):
    return x.clamp(0.0, 1.0)


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def material(geom, n, v, lamps, trans):
    # Soft key, cool fill and a back strip. Keep specular lobes separate
    # from the smoke field. The three lights are fixed in world space.
    cosv = saturate(dot(n, v))
    reflection = 2.0 * cosv * n - v
    if geom.sphere:
        # Broad area reflections with a dark, tilted studio flag.
        gold = rgb([1.0, 0.50, 0.052])
        rgb0 = gold * (0.004 + 0.023 * (n[:, 1:2] + 0.42).clamp(min=0))
        rgb0 += rgb([1.36, 0.917, 0.35]) * (1.0 - cosv) ** 3
        for light, through, strength in zip(lamps, trans, [0.083, 1.25, 0.036]):
            diffuse = saturate(dot(n, light.to_light))
            rgb0 += gold * strength * diffuse**1.45 * through.sqrt()

        def lobe(axis, spread):
            return torch.exp(spread * (dot(reflection, F.normalize(rgb(axis), dim=0)) - 1.0))

        ceiling = reflection[:, 1:2] + 0.62 * reflection[:, 0:1]
        key = torch.sigmoid((ceiling - 0.66) * 6.0) * trans[0].sqrt()
        floor = torch.sigmoid((-ceiling - 0.745) * 6.0) * trans[2].sqrt()
        rgb0 += rgb([1.17, 0.66, 0.092]) * key + rgb([1.27, 0.74, 0.154]) * floor
        rgb0 += rgb([1.04, 0.67, 0.196]) * lobe([-0.88, 0.23, -0.34], 2.55) * trans[0].sqrt()
        rgb0 += rgb([1.83, 1.21, 0.45]) * lobe([0.28, 0.88, -0.46], 6.8) * trans[1].sqrt()
        rgb0 += rgb([0.89, 0.55, 0.184]) * lobe([-0.42, -0.73, -0.36], 3.8) * trans[2].sqrt()
        rgb0 += rgb([1.17, 0.945, 0.47]) * lobe([-0.74, 0.915, 0.046], 14.0) * trans[0].sqrt()
        return rgb0 / (1.0 + 0.59 * rgb0)
    # A vermilion glazed clay material for Suzanne.
    paint = rgb([0.992, 0.092, 0.076])
    c = paint * (0.012 + 0.045 * (n[:, 1:2] + 0.4).clamp(min=0))
    fresnel = 0.033 + 0.69 * (1.0 - cosv) ** 5
    for lamp, through, power, gloss, temperature in zip(
        lamps,
        trans,
        [1.56, 1.64, 0.187],
        [25.0, 53.0, 32.0],
        [[1.0, 0.91, 0.86], [0.92, 0.93, 1.0], [0.88, 0.89, 0.96]],
    ):
        l = lamp.to_light
        H = F.normalize(l + v, dim=-1)
        glossiness = saturate(dot(n, H)) ** gloss
        diffuse = saturate((dot(n, l) + 0.155) / 1.155)
        c += power * rgb(temperature) * through * (paint * diffuse + glossiness * fresnel * 6.2)
    c += rgb([0.53, 0.178, 0.117]) * (1.0 - cosv) ** 3 * (0.45 + 0.55 * saturate(n[:, 1:2]))
    return c / (1.0 + 0.379 * c)


def shade(geom, lens, x, mass, ori, dep, P, N, lamps):
    mask = dep < 50.0
    points = P[mask]
    normals = F.normalize(N[mask], dim=-1)
    view = F.normalize(ori - points, dim=-1)
    smoke, objects = zip(*[light.evaluate(x, mass, lens.shadow, points) for light in lamps])
    base = material(geom, normals, view, lamps, objects)
    bg = torch.zeros_like(P)
    bg[mask] = base
    if geom.sphere:
        palette = [
            [0.016, 0.004, 0.030],
            [0.352, 0.155, 0.495],
            [0.246, 0.102, 0.46],
            [0.056, 0.021, 0.106],
        ]
    else:
        palette = [
            [0.033, 0.036, 0.042],
            [0.528, 0.514, 0.503],
            [0.353, 0.366, 0.401],
            [0.095, 0.093, 0.088],
        ]
    c = (
        rgb(palette[0])[None]
        + smoke[0] * rgb(palette[1])
        + smoke[1] * rgb(palette[2])
        + smoke[2] * rgb(palette[3])
    )
    return (c * lens.gain).contiguous(), bg, mask


@wp.kernel
def near_splats(
    offsets: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    mu: wp.array(dtype=wp.vec2),
    conic: wp.array(dtype=wp.vec3),
    tau: wp.array(dtype=float),
    color: wp.array(dtype=wp.vec3),
    depth: wp.array(dtype=float),
    surface: wp.array2d(dtype=float),
    block: int,
    ntx: int,
    output: wp.array2d(dtype=wp.vec4),
):
    idx = wp.tid()
    tile = idx / (block * block)
    lane = idx % (block * block)
    x = (tile % ntx) * block + lane % block
    y = (tile / ntx) * block + lane / block
    if x >= surface.shape[1] or y >= surface.shape[0]:
        return
    begin = offsets[tile]
    end = offsets[tile + 1]
    pixel = wp.vec2(float(x) + 0.5, float(y) + 0.5)
    stop = surface[y, x]
    value = wp.vec3(0.0)
    alpha = float(0.0)
    for k in range(begin, end):
        j = ids[k]
        if depth[j] > stop:
            break
        d = mu[j] - pixel
        c = conic[j]
        e = 0.5 * (c[0] * d[0] * d[0] + c[2] * d[1] * d[1]) + c[1] * d[0] * d[1]
        if e < 8.0:
            power = tau[j] * wp.exp(-e)
            a = power * (1.0 - power * (0.5 - power * (1.0 / 6.0)))
            if power > 0.03:
                a = 1.0 - wp.exp(-power)
            fragment = (1.0 - alpha) * a
            value += fragment * color[j]
            alpha += fragment
            if alpha > 0.99997:
                break
    output[y, x] = wp.vec4(value[0], value[1], value[2], alpha)


def raster(x, colors, sigma, mass, view, K, depth):
    h, w = depth.shape
    q = x.new_zeros((len(x), 4))
    q[:, 0] = 1.0
    scales = sigma[:, None].expand(-1, 3).contiguous()
    rad, mu, z, Q, aa = gsplat.fully_fused_projection(
        x,
        None,
        q,
        scales,
        view,
        K,
        w,
        h,
        eps2d=0.24,
        calc_compensations=True,
        opacities=None,
        packed=False,
    )
    rad = torch.ceil(rad.float() * (4.0 / 3.33)).int()
    tile = 8
    tx, ty = (w + tile - 1) // tile, (h + tile - 1) // tile
    _, keys, ids = gsplat.isect_tiles(mu, rad, z, tile, tx, ty)
    off = gsplat.isect_offset_encode(keys, 1, tx, ty).flatten()
    off = torch.cat((off, off.new_full((1,), len(ids))))
    weight = (mass / (2 * pi * sigma.square()) * aa[0]).contiguous()
    rgba = x.new_empty((h, w, 4))
    wp.launch(
        near_splats,
        tx * ty * tile * tile,
        [
            i32(off),
            i32(ids),
            wp.from_torch(mu[0], dtype=wp.vec2),
            vec(Q[0]),
            wp.from_torch(weight),
            vec(colors),
            wp.from_torch(z[0]),
            as_wp(depth),
            tile,
            tx,
            wp.from_torch(rgba, dtype=wp.vec4),
        ],
    )
    return rgba


class Studio:
    def __init__(self, src, settings, lens):
        self.lens = lens
        self.s = settings["study"]
        self.settings = settings
        self.geom = Geometry(src, self.s)
        self.lights = [
            Lamp(self.geom, direction, lens.light_res, softness)
            for direction, softness in [
                ((0.75, -0.91, -0.54), 7),
                ((-0.69, -0.47, 0.82), 5),
                ((-0.67, 0.32, -0.51), 9),
            ]
        ]

    def frame(self, f, progress, xyz):
        l = self.lens
        s = self.s
        view, K, origin, depth, pos, norm, stats = viewpoint(l, self.geom, progress)
        X = torch.tensor(xyz, dtype=torch.float32, device="cuda")
        t = (f + 1) * s["interval"]
        if s["rate"] > 0:
            n = torch.arange(len(X), device="cuda", dtype=torch.int32)
            age = t - (n // s["rate"]).float() * self.settings["dt"]
        else:
            age = X.new_full((len(X),), t)
        sigma = (l.radius**2 + l.diffusion**2 * age).sqrt()
        mass = l.extinction * self.settings["volume"]
        color, bg, mask = shade(self.geom, l, X, mass, origin, depth, pos, norm, self.lights)
        rgba = raster(X, color, sigma, mass, view, K, depth)
        a = rgba[:, :, 3:4]
        fg = rgba[:, :, :3]
        linear = display(fg + (1.0 - a) * bg)
        matte = display(fg / a.clamp_min(1.0e-7)) * a + display(bg) * (1.0 - a)
        developed = matte * l.matte + (1.0 - l.matte) * linear
        # Compress highlights smoothly without clipping the bright rim.
        peak = developed.amax(dim=2, keepdim=True)
        shoulder = 0.83 + 0.17 * (1.0 - torch.exp(-((peak - 0.83).clamp_min(0.0) / 0.17)))
        developed *= torch.where(peak > 0.83, shoulder / peak.clamp_min(0.83), 1.0)
        if l.ss > 1:
            developed = F.avg_pool2d(developed.permute(2, 0, 1), l.ss).permute(1, 2, 0)
        stats.update(
            frame=f,
            state=f,
            count=len(X),
            opacity_sum=float(a.sum()) / (l.ss * l.ss),
            apparent_area=float(mask.float().mean()),
            transmission=float(1.0 - a[mask].mean()),
            max_color=float(developed.max()),
            clipped=float((developed > 1.0).float().mean()),
        )
        if not np.isfinite(list(stats.values())).all() or stats["opacity_sum"] <= 0:
            raise RuntimeError(stats)
        pixels = torch.round(developed.clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
        return pixels, stats


@torch.no_grad()
def render(run, take, lens, start, end, indices=None, camera_end=None):
    dst = run / "renders" / take
    if Path(take).name != take or take in ("", ".", ".."):
        raise ValueError(take)
    if (
        min(
            lens.width,
            lens.height,
            lens.ss,
            lens.span,
            lens.distance,
            lens.radius,
            lens.extinction,
            lens.light_res,
            lens.zoom,
            lens.follow,
            lens.framing,
            lens.gain,
        )
        <= 0
        or not 0 <= lens.matte <= 1
        or lens.shadow < 0
    ):
        raise ValueError("Invalid view")
    dst.mkdir(exist_ok=True, parents=True)
    meta = json.loads((run / "settings.json").read_text())
    saved = json.loads((run / "complete.json").read_text())
    if end is None:
        end = saved["frames"] - 1
    if camera_end is None:
        camera_end = end
    frames = indices or list(range(start, end + 1))
    if not 0 <= start <= end < saved["frames"] or not all(
        f in saved["states"] and start <= f <= end for f in frames
    ):
        raise ValueError("Missing study state")
    params = dict(
        take=take,
        **asdict(lens),
        start=start,
        end=end,
        camera_end=camera_end,
        gsplat=gsplat.__version__,
        background=0.0,
        code=provenance(["studio.py", "boundary.py", "optics.py"]),
    )
    register_take(dst, params)
    initialize()
    studio = Studio(run, meta, lens)
    print(take, meta["study"]["scene"], params, flush=True)
    t = time.perf_counter()
    for f in frames:
        dest = dst / f"{f:04}.png"
        log = dest.with_suffix(".json")
        if dest.exists() and log.exists():
            continue
        begin = time.perf_counter()
        with np.load(run / "centers" / f"{f:04}.npz") as data:
            im, info = studio.frame(f, (f - start) / max(camera_end - start, 1), data["xyz"])
        tmp = dest.with_suffix(".part")
        Image.fromarray(im).save(tmp, format="PNG", compress_level=2)
        info.update(seconds=time.perf_counter() - begin)
        write_json(log, info)
        tmp.replace(dest)
        print(
            f"{take} frame {f} visible {info['transmission']:.1%} alpha {info['opacity_sum']:.1f} peak {info['max_color']:.2f} {info['seconds']:.2f}s total {time.perf_counter()-t:.1f}s",
            flush=True,
        )


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("take")
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    for name, value in asdict(Lens()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value))
    args = vars(parser.parse_args(argv))
    src = args.pop("run")
    name = args.pop("take")
    indices = args.pop("indices")
    start, end = args.pop("start"), args.pop("end")
    preset = defaults(json.loads((src / "settings.json").read_text())["study"]["scene"])
    lens = replace(preset, **{k: v for k, v in args.items() if v is not None})
    return src, name, lens, start, end, indices


if __name__ == "__main__":
    render(*parse())

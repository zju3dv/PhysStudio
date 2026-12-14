"""Buoyant Gaussian plumes interacting with stationary solids.

The temperature carried by the smoke is scattered to the MAC grid each step.
A continuous nozzle drives Sphere. Suzanne receives a finite warm puff.
"""
import argparse
from hashlib import sha256
from dataclasses import dataclass, asdict, replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp

from .boundary import Obstacle, load_mesh, vec
from .flow import Mac, Jet, momentum, as_wp, initialize
from .simulate import dump, write_json, provenance

wp.set_module_options({"enable_backward": False})


@dataclass
class Plume:
    scene: str = "sphere"
    n: int = 112
    frames: int = 210
    interval: float = 0.02
    substeps: int = 4
    seed: int = 397
    stride: int = 1
    save_flow: int = 64
    ox: float = 0.0
    oy: float = -0.244
    oz: float = 0.036
    size: float = 0.319
    pitch: float = 0.0
    skin: float = 0.205
    detail: int = 3
    sx: float = 0.0
    sy: float = -0.821
    sz: float = -0.035
    radius: float = 0.253
    height: float = 0.061
    initial: int = 0
    rate: int = 700
    stop: float = 9.0
    speed: float = 0.65
    relax: float = 0.037
    forcing: float = 0.7
    phase: float = 1.92
    swirl: float = 0.067
    heat: float = 1.45
    cooling: float = 0.58
    mix: float = 0.84
    visc: float = 0.00024
    hyper: float = 0.009
    drive_radius: float = 1.0
    drive_height: float = 1.0
    convergence: float = 0.033
    core_heat: float = 0.0
    decorrelate: int = 1
    safety: float = 4.0
    refinement: int = 1


def defaults(scene):
    if scene == "sphere":
        return Plume()
    if scene == "suzanne":
        return Plume(
            scene=scene,
            oy=-0.20,
            oz=0.004,
            size=0.660,
            pitch=-9.0,
            sy=-0.76,
            sz=-0.078,
            radius=0.274,
            height=0.109,
            initial=530000,
            rate=0,
            speed=1.04,
            stop=0.19,
            relax=0.041,
            forcing=0.87,
            phase=0.58,
            swirl=0.093,
            heat=1.60,
            cooling=0.36,
            visc=0.000185,
            hyper=0.007,
            frames=208,
        )
    raise ValueError(scene)


def parse(argv=None):
    name = argparse.ArgumentParser(add_help=False)
    name.add_argument("scene", choices=("sphere", "suzanne"))
    name.add_argument("out", type=Path)
    p = argparse.ArgumentParser(parents=[name], description=__doc__)
    p.add_argument("--asset", type=Path)
    for key, v in asdict(Plume()).items():
        if key != "scene":
            p.add_argument("--" + key.replace("_", "-"), type=type(v))
    args = vars(p.parse_args(argv))
    preset = defaults(args.pop("scene"))
    out = args.pop("out")
    asset = args.pop("asset")
    return out, replace(preset, **{k: v for k, v in args.items() if v is not None}), asset


@wp.struct
class Emitter:
    center: wp.vec3
    radius: float
    height: float
    speed: float
    relax: float
    forcing: float
    phase: float
    swirl: float
    heat: float
    stop: float
    cooling: float
    mix: float
    weight: float
    convergence: float
    dt: float
    h: float
    initial: int
    rate: int


@wp.kernel
def scatter_temperature(
    x: wp.array(dtype=wp.vec3),
    initial_heat: wp.array(dtype=float),
    heat: wp.array3d(dtype=float),
    q: Emitter,
    t: float,
):
    i = wp.tid()
    age = t
    if q.rate > 0:
        age -= float((i - q.initial) / q.rate) * q.dt
    amount = initial_heat[i] * q.weight * wp.exp(-q.cooling * age)
    size = wp.vec3(float(heat.shape[0]), float(heat.shape[1]), float(heat.shape[2]))
    p = x[i] / q.h + 0.5 * (size - wp.vec3(1.0))
    m = wp.vec3i(p)
    for axis in range(3):
        if p[axis] < 0.0 or m[axis] + 1 >= heat.shape[axis]:
            return
    a = p - wp.vec3(m)
    for j in range(2):
        for k in range(2):
            for l in range(2):
                w = (
                    (1.0 - wp.abs(a[0] - float(j)))
                    * (1.0 - wp.abs(a[1] - float(k)))
                    * (1.0 - wp.abs(a[2] - float(l)))
                )
                wp.atomic_add(heat, m[0] + j, m[1] + k, m[2] + l, w * amount)


@wp.kernel
def apply_source(
    q: Emitter,
    heat: wp.array3d(dtype=float),
    u: wp.array4d(dtype=float),
    result: wp.array4d(dtype=float),
    t: float,
    step: float,
):
    i, j, k = wp.tid()
    if j > 0:
        c = 0.5 * (heat[i, j - 1, k] + heat[i, j, k])
        # Saturate the scalar concentration for large particle overlaps.
        amp = c / (1.0 + q.mix * c)
        result[1, i, j, k] += step * q.heat * amp
    n = wp.vec3(float(heat.shape[0]), float(heat.shape[1]), float(heat.shape[2]))
    p = (wp.vec3(float(i), float(j), float(k)) + wp.vec3(0.5) - 0.5 * n) * q.h - q.center
    if (
        t >= q.stop
        or wp.abs(p[1]) > 1.45 * q.height + q.h
        or p[0] * p[0] + p[2] * p[2] > 2.2 * q.radius * q.radius
    ):
        return
    for axis in range(3):
        face = p
        face[axis] -= 0.5 * q.h
        x = face[0] / q.radius
        z = face[2] / q.radius
        y = face[1] / q.height
        r2 = x * x + z * z
        theta = wp.atan2(z, x)
        phase = q.phase + t * 2.05
        e = q.forcing
        # A perturbed circular profile and a weak tangential component at the source.
        lip = e * (
            0.063 * wp.sin(5.0 * theta + phase)
            + 0.045 * wp.sin(8.0 * theta - 2.2 * phase)
            + 0.035 * wp.cos(3.0 * theta - 0.5 * phase)
        )
        envelope = wp.smoothstep(0.0, 1.0, 3.35 * (1.025 + lip - r2)) * wp.smoothstep(
            0.0, 1.0, 2.35 * (1.0 - y * y)
        )
        if envelope > 0.0:
            modulation = 1.0 + e * (
                0.114 * wp.sin(5.0 * x + phase) * wp.sin(6.5 * z - phase)
                + 0.082
                * wp.sin(11.0 * x + 3.6 * z + 3.2 * phase)
                * wp.cos(9.0 * z - 5.0 * x + phase)
                + 0.098 * wp.sin(9.5 * t + phase)
            )
            v = wp.vec3(
                -q.swirl * z - q.convergence * x + 0.014 * e * wp.sin(phase),
                1.0 - 0.105 * r2,
                q.swirl * x - q.convergence * z + 0.016 * e * wp.cos(2.1 * phase),
            )
            ramp = wp.smoothstep(0.0, 0.078, q.stop - t)
            result[axis, i, j, k] += (
                step
                * (ramp * envelope / q.relax)
                * (q.speed * modulation * v[axis] - u[axis, i, j, k])
            )


def emitter(study, mac, dt, volume):
    q = Emitter()
    q.center = wp.vec3(study.sx, study.sy, study.sz)
    for name in (
        "speed",
        "relax",
        "forcing",
        "phase",
        "swirl",
        "heat",
        "stop",
        "cooling",
        "mix",
        "initial",
        "rate",
        "convergence",
    ):
        setattr(q, name, getattr(study, name))
    q.radius = study.drive_radius * study.radius
    q.height = study.drive_height * study.height
    q.dt = dt
    q.h = mac.q.h
    q.weight = volume / (q.h**3)
    return q


def jet_config(s):
    # Reuse the MAC momentum stencil with the counterflow source disabled.
    q = Jet()
    q.h = 2.0 / s.n
    q.radius = 0.01
    q.y0 = 0.0
    q.relax = 1.0
    q.stop = -1.0
    q.visc = s.visc
    q.hyper = s.hyper
    return q


def samples(s, dt):
    active = min(int(math.ceil(s.stop / dt)), s.frames * s.substeps)
    count = s.initial + active * s.rate
    coords = torch.quasirandom.SobolEngine(3, scramble=True, seed=s.seed).draw(count).cuda()
    a, b, c = coords.unbind(1)
    if s.rate and s.decorrelate:
        # Cranley-Patterson rotations break alignment of successive batches.
        batch = torch.arange(count, device="cuda", dtype=torch.int32) // s.rate
        a = torch.frac(a + torch.frac(batch * 0.618033989))
        c = torch.frac(c + torch.frac(batch * 0.414213562))
    theta = 2 * math.pi * a
    # Use the same area when changing sampling rate. A rounded cylinder
    # defines the packet. Source mass is volume for a puff or flux*dt for a jet.
    r = b.sqrt() * s.radius * (0.955 + 0.019 * s.forcing * torch.sin(theta * 5 + s.phase))
    p = 2 * c - 1.0
    y = s.height * p * torch.clamp(1.0 - (r / s.radius) ** 8, min=0.01).sqrt()
    y += s.height * s.forcing * 0.042 * torch.sin(theta * 7.0 + 0.8) * (r / s.radius) ** 2
    xyz = torch.stack((s.sx + r * torch.cos(theta), s.sy + y, s.sz + r * torch.sin(theta)), dim=1)
    if s.initial:
        volume = math.pi * s.radius**2 * (2 * s.height) / s.initial
    else:
        volume = math.pi * s.radius**2 * s.speed * dt / s.rate
    # A cold rim at launch can trail the warmer core of the packet.
    initial_heat = 1.0 - s.core_heat * torch.clamp(b**2 + 0.50 * p.square(), max=1.0)
    return xyz, volume, active, initial_heat.contiguous()


class Simulation:
    def __init__(self, s, payload):
        self.spec = s
        self.q = jet_config(s)
        self.dt = s.interval / s.substeps
        self.flow = Mac((s.n, 5 * s.n // 4, s.n), self.q)
        self.solid = Obstacle(self.flow, s, payload)
        self.x, self.volume, self.active, self.initial_heat = samples(s, self.dt)
        self.source = emitter(s, self.flow, self.dt, self.volume)
        self.heat = torch.empty_like(self.flow.tmp)
        self.count = s.initial
        self.steps = 0

    def step(self):
        s = self.spec
        n, m, l = self.flow.shape
        u, a, b = self.flow.buffers
        dt = self.dt
        t = dt * self.steps
        if self.steps < self.active:
            self.count += s.rate
        x = self.x[: self.count]
        self.heat.zero_()
        wp.launch(
            scatter_temperature,
            len(x),
            [vec(x), wp.from_torch(self.initial_heat), as_wp(self.heat), self.source, t],
        )
        for original, dest, time0, coeff in (
            (u, a, t, 1.0),
            (a, b, t + dt, 0.25),
            (b, a, t + 0.5 * dt, 2.0 / 3.0),
        ):
            wp.launch(
                momentum,
                (3 * n, m, l),
                [as_wp(original), as_wp(u), as_wp(dest), self.q, time0, dt, coeff],
            )
            wp.launch(
                apply_source,
                (n, m, l),
                [self.source, as_wp(self.heat), as_wp(original), as_wp(dest), time0, dt * coeff],
            )
            self.solid.project(dest)
            for _ in range(1, s.refinement):
                self.solid.project(dest)
        self.solid.trace(u, a, x, dt)
        self.flow.buffers[0], self.flow.buffers[1] = a, u
        self.steps += 1


def solve(out, s, asset=None):
    if (s.initial > 0) == (s.rate > 0) or min(s.initial, s.rate) < 0:
        raise ValueError("Use either a finite volume or a continuous source")
    if (
        not 0 <= s.core_heat <= 1
        or min(s.drive_height, s.drive_radius, s.skin, s.refinement) <= 0
        or s.safety < 3
    ):
        raise ValueError("Invalid source profile or safety margin")
    if min(s.visc, s.hyper, s.cooling, s.mix, s.heat, s.save_flow) < 0 or not 0 <= s.forcing <= 2.0:
        raise ValueError("Invalid source, transport coefficient or checkpoint interval")
    if (
        min(
            s.radius,
            s.height,
            s.size,
            s.interval,
            s.relax,
            s.speed,
            s.substeps,
            s.frames,
            s.detail,
            s.stride,
            s.stop,
        )
        <= 0
        or s.n < 48
        or s.n % 8
    ):
        raise ValueError("Invalid parameters or spacing")
    if (
        abs(s.sy) + 1.1 * s.height > 1.25 - s.safety * 2 / s.n
        or abs(s.sx) + 1.1 * s.radius > 1.0 - s.safety * 2 / s.n
        or abs(s.sz) + 1.1 * s.radius > 1.0 - s.safety * 2 / s.n
    ):
        raise ValueError("Place the inlet within the tracer stencil")
    if s.scene == "suzanne" and (not asset or not asset.is_file()):
        raise ValueError("Generate the solid mesh and pass --asset")
    out.mkdir(exist_ok=False, parents=True)
    folder = out / "centers"
    folder.mkdir()
    start = time.perf_counter()
    payload = None
    if s.scene == "suzanne":
        payload = load_mesh(asset, (s.ox, s.oy, s.oz), s.size, s.pitch)
        dump(out / "surface.npz", **payload)
    sim = Simulation(s, payload)
    h = sim.q.h
    flow = sim.flow
    solid = sim.solid
    meta = dict(
        study=asdict(s),
        shape=list(flow.shape),
        dt=sim.dt,
        h=h,
        volume=sim.volume,
        source_sha256=provenance(["flow.py", "plume.py", "boundary.py", "simulate.py"]),
        torch=torch.__version__,
        warp=wp.__version__,
        gpu=torch.cuda.get_device_name(0),
        boundary_faces=len(solid.indices),
        volume_solid=solid.solid_volume,
    )
    if payload is not None:
        meta["asset_sha256"] = sha256(asset.read_bytes()).hexdigest()
        meta["surface_sha256"] = sha256((out / "surface.npz").read_bytes()).hexdigest()
    write_json(out / "settings.json", meta)
    dump(out / "solid.npz", mask=solid.cells.cpu().numpy())
    if float(solid.distance(sim.x).min()) <= 2 * h:
        raise ValueError("Source overlaps solid")
    hbox = torch.tensor(flow.shape, device="cuda") * 0.5 * h
    print(
        "Ready",
        s.scene,
        asdict(s),
        "init seconds",
        round(time.perf_counter() - start, 2),
        flush=True,
    )
    steps = 0
    saved = []
    fields = []
    checked = 0
    done = "requested"
    with (out / "flow.jsonl").open("x") as log:
        for i in range(s.frames):
            for _ in range(s.substeps):
                sim.step()
                checked += sim.count
                steps += 1
            x = sim.x[: sim.count]
            lo, hi = x.amin(0), x.amax(0)
            margin = float((hbox - torch.maximum(hi, -lo)).min() / h)
            speed = float(flow.u.abs().amax())
            cf = speed * sim.dt / h
            d = flow.div(flow.u) / h
            near = solid.distance(x)
            guards = solid.touches.tolist()
            info = dict(
                index=i,
                t=steps * sim.dt,
                count=len(x),
                margin_cells=margin,
                max_axis_speed=speed,
                cfl=cf,
                div_max=float(d.abs().amax()),
                div_rms=float(d.square().mean().sqrt()),
                min_clearance=float(near.min()),
                energy=float((0.5 * h**3) * flow.u.square().sum()),
                guards=guards[0],
                fallback=guards[1],
                particle_steps=checked,
                above=float(
                    (x[:, 1] > s.oy + s.size * (0.5 if s.scene == "sphere" else 0.37))
                    .float()
                    .mean()
                ),
                at_height=float(((x[:, 1] - s.oy).abs() < 0.05).float().mean()),
                blocked_max=float(torch.where(solid.blocked, flow.u, 0.0).abs().max()),
                min_x=float(lo[0]),
                max_x=float(hi[0]),
                min_y=float(lo[1]),
                max_y=float(hi[1]),
                min_z=float(lo[2]),
                max_z=float(hi[2]),
                mean_y=float(x[:, 1].mean()),
            )
            if (
                not np.isfinite(list(info.values())).all()
                or cf > 0.95
                or info["min_clearance"] <= 0
                or info["div_max"] > 0.003
                or margin < 2.15
            ):
                raise RuntimeError(f"Integration limits at {i}: {info}")
            final = i == s.frames - 1 or margin < s.safety
            if margin < s.safety:
                done = "stencil_margin"
            log.write(json.dumps(info) + "\n")
            log.flush()
            if i % s.stride == 0 or final:
                dump(folder / f"{i:04}.npz", xyz=x.cpu().numpy())
                saved.append(i)
            if s.save_flow and (i % s.save_flow == 0 or final):
                dump(out / f"mac_{i:04}.npz", u=flow.u.cpu().numpy(), h=h, time=steps * sim.dt)
                fields.append(i)
            if i % 10 == 0 or final:
                print(
                    f"{i:04} n {len(x)} y {lo[1]:.3f}..{hi[1]:.3f} x {lo[0]:.3f}..{hi[0]:.3f} above {info['above']:.1%} cfl {cf:.3f} div {info['div_max']:.2g} guard {guards[0]/checked:.3%} {time.perf_counter()-start:.2f}s",
                    flush=True,
                )
            if final:
                break
    write_json(
        out / "complete.json",
        dict(
            last=info,
            steps=steps,
            frames=i + 1,
            seconds=time.perf_counter() - start,
            states=saved,
            fields=fields,
            reason=done,
        ),
    )


def main():
    out, s, asset = parse()
    initialize()
    solve(out, s, asset)


if __name__ == "__main__":
    main()

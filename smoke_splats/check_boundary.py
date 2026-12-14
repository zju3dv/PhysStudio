"""Projection and particle-wall regression checks for both solid shapes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from .boundary import load_mesh, Obstacle
from .flow import initialize, Jet, Mac


def test(scene, n, asset):
    start = time.perf_counter()
    q = Jet()
    q.h = 2.0 / n
    flow = Mac([n, 5 * n // 4, n], q)
    study = SimpleNamespace(
        scene=scene,
        ox=0.0,
        oy=-0.23,
        oz=0.0,
        size=0.356 if scene == "sphere" else 0.61,
        skin=0.19,
        detail=3,
    )
    data = None
    if scene == "suzanne":
        data = load_mesh(asset, (0.0, study.oy, 0.0), study.size, -8.0)
    obstacle = Obstacle(flow, study, data)
    torch.manual_seed(7358)
    flow.u.normal_()
    org = flow.u.clone()
    before = flow.div(flow.u).norm().item()
    obstacle.project(flow.u)
    d = flow.div(flow.u) / q.h
    peak = d.abs().amax().item()
    rms = d.square().mean().sqrt().item()
    ratio = d.norm().item() * q.h / before
    solid = flow.u[obstacle.blocked].abs().max().item()
    ref = flow.u.clone()
    obstacle.project(flow.u)
    second = float((flow.u - ref).norm() / ref.norm())
    orth = float((ref * (org - ref)).sum().abs() / ref.square().sum())
    flow.u.zero_()
    flow.u[1] = 1.0
    obstacle.project(flow.u)
    uniform_div = (flow.div(flow.u) / q.h).abs().amax().item()
    tracer = torch.rand((99000, 3), device="cuda") - 0.5
    tracer[:, 1] = study.oy - 0.37
    span = tracer.clone()
    for i in range(n // 2):
        obstacle.trace(flow.u, flow.u, tracer, 0.8 / n)
    nearest = float(obstacle.distance(tracer).min())
    displacement = float(torch.linalg.vector_norm((tracer - span)[:, ::2], dim=1).max())
    info = dict(
        scene=scene,
        shape=flow.shape,
        faces=len(obstacle.indices),
        ratio=ratio,
        rms=rms,
        max_div=peak,
        blocked_peak=solid,
        idempotence=second,
        orthogonality=orth,
        uniform_div=uniform_div,
        minimum_clearance=nearest,
        min_clearance_cells=nearest / q.h,
        deflected=displacement,
        guards=obstacle.touches.tolist(),
        seconds=time.perf_counter() - start,
    )
    print(json.dumps(info, indent=2), flush=True)
    assert solid == 0 and peak < 0.002 and rms < 0.0001 and ratio < 2e-6
    assert second < 1.0e-6 and orth < 1e-6 and nearest > 0.0 and displacement > 0.04
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--n", type=int, default=96)
    a = p.parse_args()
    initialize()
    a.output.mkdir(parents=True, exist_ok=False)
    for name in ("sphere", "suzanne"):
        (a.output / (name + ".json")).write_text(
            json.dumps(test(name, a.n, a.asset), indent=2) + "\n"
        )

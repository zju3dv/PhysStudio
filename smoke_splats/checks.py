"""Operator, interpolation and time-step checks on the same GPU as the study."""
import argparse
import json
from pathlib import Path

import torch
from .flow import initialize, Jet, Mac


def check():
    initialize()
    torch.manual_seed(133)
    q = Jet()
    q.h = 1.0 / 32
    q.y0 = 0.5
    q.radius = 0.1
    q.relax = 0.1
    q.stop = -1.0
    flow = Mac([32, 64, 32], q)
    flow.u.normal_()
    before = flow.div(flow.u).norm().item()
    flow.project(flow.u)
    after = flow.div(flow.u).norm().item()
    ref = flow.u.clone()
    flow.project(flow.u)
    idem = ((flow.u - ref).norm() / ref.norm()).item()
    # A symmetric derivative over a single spline piece is exact in
    # the normal direction up to float32 arithmetic.
    ijk = (
        torch.rand((8192, 3), device="cuda") * 0.5
        + 0.25
        + torch.randint(4, 27, (8192, 3), device="cuda")
    )
    points = (ijk + 0.5 - torch.tensor([16, 32, 16], device="cuda")) * q.h
    trace = torch.zeros(len(points), device="cuda")
    for j in range(3):
        eps = torch.zeros(3, device="cuda")
        eps[j] = q.h * 0.125
        trace += (flow.at(points + eps) - flow.at(points - eps))[:, j] / 0.25
    slope = trace.abs().max().item()
    u = torch.tensor([0.38, 0.08, -0.13], device="cuda")
    flow.u.copy_(u[:, None, None, None].expand_as(flow.u))
    x = points.clone()
    flow.step(x, 0.0, 0.002)
    trans = (x - (points + 0.002 * u)).abs().max().item()
    drift = (flow.u - u[:, None, None, None]).abs().max().item()
    result = dict(
        projection_ratio=after / before,
        idempotence=idem,
        cell_trace_max=slope,
        translation_error=trans,
        uniform_drift=drift,
    )
    print(json.dumps(result, indent=2))
    assert after < 2.0e-6 * before and idem < 1.0e-6
    assert slope < 6.0e-5 and trans < 1.0e-6 and drift < 1.0e-6
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "operators.json").write_text(json.dumps(check(), indent=2) + "\n")

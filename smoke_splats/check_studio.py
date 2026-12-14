"""Check optical compositing at smooth and triangulated opaque surfaces."""
import argparse
import json
import math
from pathlib import Path

import torch

from .flow import initialize
from .studio import Geometry, Lens, viewpoint, raster, Lamp


@torch.no_grad()
def check(run):
    meta = json.loads((run / "settings.json").read_text())
    s = meta["study"]
    g = Geometry(run, s)
    w, h = 129, 145
    lens = Lens(
        width=w, height=h, angle=0.0, elevation=0.0, focus=s["oy"], zoom=1.0, distance=4.0, span=1.1
    )
    view, K, eye, depth, pos, normal, _ = viewpoint(lens, g, 0.0)
    valid = depth < 50.0
    y, x = h // 2, w // 2
    assert bool(valid[y, x]) and valid.float().mean() > 0.02
    n_error = float((torch.linalg.vector_norm(normal[valid], dim=1) - 1.0).abs().amax())
    projection = pos[valid] @ view[0, :3, :3].T + view[0, :3, 3]
    z_error = float((projection[:, 2] - depth[valid]).abs().amax())
    xy = (projection @ K[0].T)[:, :2] / projection[:, 2:]
    raster_error = float((xy - (valid.nonzero().flip(1).float() + 0.5)).abs().amax())
    assert z_error < 2.0e-6 and n_error < 1.0e-5 and raster_error < 2.0e-4
    p = pos[y, x].clone()
    if g.sphere:
        assert abs(float(p[2]) - s["oz"] - 0.5 * s["size"]) < 1.0e-5
    sigma = 0.018
    tau = 0.0037
    count = 179
    front = p.clone()
    rear = p.clone()
    front[2] += 0.09
    rear[2] -= 1.1 * s["size"]
    points = torch.stack((rear, front)).repeat_interleave(count, dim=0)
    colors = torch.zeros_like(points)
    colors[:count, 2] = 1.0
    colors[count:, 0] = 1.0
    scales = points.new_full((2 * count,), sigma)
    mass = 2.0 * math.pi * sigma**2 * tau
    z0 = (eye[2] - front[2]).item()
    var = (sigma * K[0, 0, 0].item() / z0) ** 2
    target = -math.expm1(-count * tau * var / (var + 0.24))
    result = raster(points, colors, scales, mass, view, K, depth)
    reverse = raster(points.flip(0), colors.flip(0), scales, mass, view, K, depth)
    error = float((result - reverse).abs().amax())
    unobstructed = raster(points, colors, scales, mass, view, K, torch.full_like(depth, 100.0))
    red, green, blue, alpha = result[y, x].tolist()
    blue_free = unobstructed[y, x, 2].item()
    # Point on the back side is shadowed. The point in front is lit.
    light = Lamp(g, (0.0, 0.0, -1.0), 128, 3)
    light_pass, _ = light.evaluate(torch.stack((rear, front)), 0.0, 1.0, p.view(1, 3))
    stats = dict(
        scene=s["scene"],
        surface_pixels=int(valid.sum()),
        normal_error=n_error,
        depth_error=z_error,
        projection_error_px=raster_error,
        expected_alpha=target,
        red=red,
        green=green,
        occluded_blue=blue,
        alpha=alpha,
        unoccluded_blue=blue_free,
        reorder_error=error,
        back_light=float(light_pass[0]),
        front_light=float(light_pass[1]),
    )
    print(json.dumps(stats, indent=2), flush=True)
    assert error < 1.0e-5 and abs(alpha - target) < 2.0e-5 and abs(red - alpha) < 1.0e-6
    assert blue == green == 0.0 and blue_free > 0.1
    assert stats["back_light"] < 0.5 and stats["front_light"] > 0.95
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    opt = p.parse_args()
    initialize()
    stats = [check(path) for path in opt.runs]
    opt.report.parent.mkdir(exist_ok=True, parents=True)
    with opt.report.open("x") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

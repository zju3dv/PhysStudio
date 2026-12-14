"""Exercise faint splats, sort order and motion-independent attenuation."""
import argparse
import json
import math
from pathlib import Path

import torch
from .flow import initialize
from .optics import camera, raster, light_depth


@torch.no_grad()
def check():
    initialize()
    w, h = 97, 81
    view, K = camera(w, h, 0, 0, 2.0, 4.0)
    sigma = 0.055
    tau = 0.00125
    mass = 2 * math.pi * sigma**2 * tau
    copies = 256
    x = torch.zeros((copies, 3), device="cuda")
    color = torch.ones_like(x)
    scale = x.new_full((copies,), sigma)
    pic = raster(x, color, scale, mass, view, K, w, h)
    stock = raster(x, color, scale, mass, view, K, w, h, native=True)
    var = (h * sigma / 2) ** 2
    peak = copies * tau * var / (var + 0.24)
    expected = -math.expm1(-peak)
    observed = pic[h // 2, w // 2, 3].item()
    error = abs(observed - expected)
    stock_alpha = stock[h // 2, w // 2, 3].item()
    # Integrate the projected column over a finite support disk.
    mass_ratio = -torch.log1p(-pic[:, :, 3]).sum().item() / (mass * copies * (h / 2) ** 2)
    opaque = 2.0
    x2 = torch.tensor([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]], device="cuda")
    c2 = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], device="cuda")
    t2 = 2 * math.pi * sigma**2 * opaque
    s2 = scale[:2]
    front = raster(x2, c2, s2, t2, view, K, w, h)
    rev = raster(x2.flip(0), c2.flip(0), s2, t2, view, K, w, h)
    reorder = (front - rev).abs().max().item()
    red, _, blue, total = front[h // 2, w // 2].tolist()
    # A parallel light travels along +z. The farther splat is in shadow.
    depth = light_depth(x2, (0.0, 0.0, 1.0), 0.001, n=80)
    result = dict(
        tau=tau,
        copies=copies,
        peak_alpha=observed,
        analytical=expected,
        error=error,
        stock_alpha=stock_alpha,
        integral_ratio=mass_ratio,
        reordering_error=reorder,
        front_red=red,
        far_blue=blue,
        coverage=total,
        shadow_near=float(depth[0]),
        shadow_far=float(depth[1]),
    )
    print(json.dumps(result, indent=2))
    assert error < 1.0e-5 and abs(mass_ratio - 1) < 0.001
    assert 0.0 < blue < red < total <= 1.0 and reorder < 1.0e-5
    assert depth[1] > depth[0] > 0
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "optics.json").write_text(json.dumps(check(), indent=2) + "\n")

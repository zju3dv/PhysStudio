"""Convergence and physical consistency tests for the camera and orbital states."""
import argparse
import os
import json
from pathlib import Path
import numpy as np
import torch
import warp as wp
from .render import library
from . import PRESETS
from .simulate import packet, advection, NR, NA


def check(root):
    lib = library(root)
    criterion = 3 * np.sqrt(3)
    impact = np.r_[
        np.linspace(criterion - 0.003, criterion + 0.003, 2401),
        [5.3, 5.55, 6.0, 7.0, 9.0, 12.0, 15.0, 20.0],
    ].astype("f")
    data = torch.tensor(impact, device="cuda")
    cam = torch.empty((len(impact), 4), device="cuda")
    result = {}
    for D in [77, 28]:

        def rays(h):
            torch.cuda.synchronize()
            assert not lib.check(cam.data_ptr(), data.data_ptr(), len(impact), D, h)
            a = cam.cpu().numpy()
            assert (a[:, 0] >= 0).all() and np.isfinite(a).all()
            return a

        ref = rays(0.036)
        for h in [0.15, 0.115, 0.085, 0.065]:
            trial = rays(h)
            high = float(impact[trial[:, 0] == 1].min())
            low = float(impact[trial[:, 0] == 0].max())
            err = abs((low + high) / 2 - criterion) / criterion
            angles = np.max(np.abs(trial[-8:, 3] - ref[-8:, 3]))
            result[f"d{D}-step{h}"] = dict(
                last_captured=low,
                first_escaped=high,
                relative_error=err,
                max_angle_delta=float(angles),
                max_steps=int(trial[:, 1].max()),
            )
            assert err < 0.00015 and angles < 0.005 and high > low
    for name in PRESETS:
        cfg, tr = packet(name)
        assert all(np.isfinite(v).all() and len(v) == cfg["frames"] for v in tr.values())
        assert (np.diff(tr["time"]) > 0).all()
        if name == "caustic":
            # Camera roll rotates the image without changing the optical axis.
            assert np.allclose(tr["camera"][96, :2], 0)
        if name != "binary":
            continue
        m = np.array(PRESETS["binary"]["masses"])
        a = PRESETS["binary"]["separation"]
        x = tr["centers"]
        v = tr["velocities"]
        w = np.sqrt(m.sum() / a**3)
        assert np.allclose(np.linalg.norm(x[:, 0] - x[:, 1], axis=1), a)
        assert np.allclose(v[:, 0, :2], x[:, 0, 1::-1] * [w, -w])
        phase = np.unwrap(np.arctan2(*(x[:, 1] - x[:, 0])[:, :2].T))
        assert np.allclose(np.diff(phase), np.diff(tr["time"]) * w)
        bary = np.max(np.abs(np.sum(x * m[None, :, None], axis=1)))
        assert bary < 1.0e-10
        result["orbit"] = dict(barycenter_moment_max_abs=bary, separation=a, angular_velocity=w)
    # Validate the characteristic update independently on a known periodic mode.
    rings = np.broadcast_to(np.sin(np.arange(NA) * 2 * np.pi / NA), (NR, NA)).copy().astype("f")
    a = wp.array(rings, dtype=wp.float32, device="cuda:0")
    b = wp.empty_like(a)
    for clock in [-646.0, 0.0, 156.0]:
        wp.launch(advection, a.shape, inputs=[a, b, clock, 1.0], device="cuda:0")
        wp.synchronize_device("cuda:0")
        value = b.numpy()
        r = 6 * np.power(6, (np.arange(NR) + 0.5) / NR)
        ref = np.sin(np.arange(NA) * 2 * np.pi / NA - clock * r[:, None] ** (-1.5))
        error = float(abs(value - ref).max())
        assert error < 3.0e-5
        result[f"disk-{clock}"] = dict(max_error=error)
    print(json.dumps(result, indent=2))
    (root / "checks.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--gpu", default="0")
    a = p.parse_args()
    if not a.gpu.isdecimal() or not __debug__:
        p.error("Choose a numeric GPU index and run without -O")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("WARP_CACHE_PATH", str(a.root.resolve() / ".cache" / "warp"))
    check(a.root)

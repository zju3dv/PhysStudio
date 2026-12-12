"""Functional checks of transport, flexure, crowding and dry controls."""
from pathlib import Path
import argparse, json
import numpy as np
import warp as wp
from .model import PRESETS
from .solver import Anthesis


def sample(name, device, water=1.0, stiffness=1.0, no_neighbor=False, seed=None):
    c = dict(PRESETS[name], case=name, water=water, stiffness=stiffness)
    if seed is not None:
        c["seed"] = seed
    a = Anthesis(c, device)
    if no_neighbor:
        a.pairs.fill_(-1)
    first = a.advance(0.0)
    initial = first["pressure"].astype(float)
    nxt = a.advance(1.0 / a.total)
    # The first step precedes activation and the net boundary flux enters at the base.
    d = (nxt["pressure"].astype(float) - initial).sum(1)
    expected = (5 * a.n**2 * (water - initial[:, 0]) - 0.32 * initial.sum(1)) / a.total
    err = float(abs(d - expected).max())
    assert err < 2.0e-6
    for t in np.linspace(0.025, 1.0, 40):
        h = a.advance(t)
        if t == 0.5 or abs(t - 0.5) < 0.001:
            mid = h
    assert h["residual"] < 0.0001
    return first, mid, h, err


def run(device):
    wp.init()
    out = {}
    for k in PRESETS:
        # Large changes between observations and a soft, crowded whorl
        # challenge the convergence of the angular penalty.
        soft = Anthesis(dict(PRESETS[k], case=k, water=1.0, stiffness=0.4), device)
        soft_states = [soft.advance(t) for t in (0.0, 0.5, 1.0)]
        assert all(x["residual"] < 1e-5 and x["rz"][..., 0].min() > 0 for x in soft_states)
        _, mid, end, err = sample(k, device)
        start, _, dry, _ = sample(k, device, water=0.0)
        _, weak, _, _ = sample(k, device, water=0.36)
        _, _, stiff, _ = sample(k, device, stiffness=3.0)
        _, alone, _, _ = sample(k, device, no_neighbor=True)
        _, _, repeat, _ = sample(k, device)
        assert np.allclose(repeat["rz"], end["rz"], atol=1.0e-5, rtol=0.0)
        assert dry["grow"].max() == 0 and dry["pressure"].max() == 0
        assert mid["grow"].mean() > weak["grow"].mean()
        assert end["grow"].mean() > 0.95
        effect = float(np.max(abs(end["rz"] - stiff["rz"])))
        exclusion = float(np.max(abs(mid["rz"] - alone["rz"])))
        assert effect > 0.01
        if k != "lily":
            assert exclusion > 0.005
        drift = float(abs(dry["rz"] - start["rz"]).max())
        assert drift < 0.01
        out[k] = dict(
            flux_error=err,
            wet=float(mid["grow"].mean()),
            limited=float(weak["grow"].mean()),
            max_dry_motion_mm=drift,
            stiffness_effect_mm=effect,
            layer_effect_mm=exclusion,
        )
        print(k, out[k], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if not __debug__:
        p.error("Run without -O to enable the checks")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = run(a.device)
    with a.out.open("x") as f:
        json.dump(out, f, indent=2)

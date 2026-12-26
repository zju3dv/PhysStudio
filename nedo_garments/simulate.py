"""NeDO Standalone rollout adapter. Run with the official CUDA environment."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys
import hashlib
import json
import os
import time

import numpy as np

from garments import CASES, pattern, collider, motion, phase, grasp, initial

HERE = Path(__file__).resolve().parent

FPS = 24


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rollout(case, out):
    root = Path(os.environ["NEDO_ROOT"]).expanduser().resolve()
    sys.path.insert(0, str(root))
    import nedo

    if Path(nedo.__file__).resolve().parent != root / "nedo":
        raise ImportError("Unexpected NeDO package, check NEDO_ROOT")
    import torch
    from nedo.config import (
        load_config,
        load_checkpoint,
        inference_weights,
        resolve_device,
    )
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.state import State, Control
    from nedo.solver.solver import Solver

    out.mkdir(parents=True, exist_ok=True)
    n = int(os.environ.get("NEDO_FRAMES", 192))
    stride = int(os.environ.get("NEDO_SUBSTEPS", 13))
    if not 1 <= n <= 192 or stride < 1:
        raise ValueError("Invalid frame count or substeps")
    warmup = 42 if case == "trousers" else 0
    iterations = 12 if case == "trousers" else 8
    torch.cuda.set_device(0)
    dev = resolve_device()
    ckpt = root / "checkpoints/2026-12-05.pt"
    base = load_config(root / "config.yaml")
    weights = inference_weights(load_checkpoint(ckpt))
    net = LearnedOptimizer(**weights["config"]["network"]).to(dev).eval()
    net.load_state_dict(weights["network"], strict=True)
    cfg = replace(
        base.solver,
        iterations=int(os.environ.get("NEDO_ITERS", iterations)),
        cuda_graph=os.environ.get("NEDO_GRAPH", "1") == "1",
        dat=True,
        reuse_contacts=True,
        filter_rings=1,
        query_radius=0.008,
        grid_row_reserve=(512, 768),
        graph_pair_reserve=(262144, 524288),
    )
    density, bend, friction, cloth_mu, damping = {
        "fold": (0.255, 0.00011, 0.82, 0.42, 1.6),
        "hanger": (0.195, 0.00016, 0.64, 0.46, 0.49),
        "trousers": (0.30, 0.000145, 0.74, 0.46, 1.32),
    }[case]
    mat = replace(
        base.material,
        density=density,
        tri_ke=36.0,
        tri_ka=54.0,
        edge_ke=bend,
        friction=friction,
        cloth_friction=cloth_mu,
    )
    phys = replace(
        base.physics,
        dt=1 / (stride * FPS),
        gravity=9.81,
        damping_rate=damping,
        body_contact_radius=0.0038 if case == "fold" else 0.0042,
        body_contact_stiffness=1400.0,
        cloth_contact_radius=0.0028,
        cloth_contact_stiffness=700.0,
    )
    asset = pattern(case)
    b, bf = collider(case)

    def gpu(x, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=dtype)

    rest = gpu(asset["rest"])
    body = gpu(b)
    body_faces = gpu(bf, torch.long)
    builder = ModelBuilder(rest, gpu(asset["faces"], torch.long))
    model = builder.build(mat, phys, filter_rings=cfg.filter_rings)
    state = State(
        gpu(initial(asset)) if case == "trousers" else rest.clone(),
        torch.zeros_like(rest),
    )
    info = dict(
        case=case,
        solver="NeDO Standalone Solver.step_many",
        weights=ckpt.name,
        checkpoint_sha256=digest(ckpt),
        solver_sha256=digest(root / "nedo/solver/solver.py"),
        source_sha256={p: digest(HERE / p) for p in ("simulate.py", "garments.py")},
        device=str(dev),
        gpu=torch.cuda.get_device_name(dev),
        network=weights["config"]["network"],
        physics=asdict(phys),
        material=asdict(mat),
        solver_config=asdict(cfg),
        fps=FPS,
        frames=n,
        warmup_frames=warmup,
        substeps=stride,
        vertices=len(rest),
        triangles=len(asset["faces"]),
        mass_kg=float(model.vertex_mass.sum()),
        phases=[],
        samples=[],
    )
    print(json.dumps(info), flush=True)
    start = time.monotonic()
    frames, bodies, rows, masks = [], [], [], []
    active = solver = None
    terms = {}
    previous = gpu(b + motion(case, 0))
    with torch.no_grad():
        for frame in range(n):
            name = phase(case, max(0, frame - 1))
            if name != active:
                active = name
                ids, target = grasp(name, asset["tags"], state.positions.cpu().numpy())
                mask = np.zeros(len(rest), bool)
                mask[ids] = True
                # Rebuild only on regrasp. Keep actual positions, velocities and optimizer history.
                state.collision_snapshot = None
                solver = None
                solver = Solver(
                    replace(model, pinned=gpu(mask, torch.bool)),
                    net,
                    body_faces,
                    config=cfg,
                )
                info["phases"].append(dict(frame=frame, name=name, pins=len(ids)))
                print("grasp", info["phases"][-1], flush=True)
            measure = frame % 12 == 0 or frame == n - 1
            if frame == 0 and warmup:
                # Let gravitational sag settle before opening the shutter.
                for _ in range(warmup):
                    solver.step_many(
                        state,
                        [Control(previous, previous, gpu(target(0.0)))] * stride,
                        compute_last_energy=False,
                    )
            if frame:
                controls = []
                for k in range(1, stride + 1):
                    t = ((frame - 1) * stride + k) * phys.dt
                    nxt = body if case == "fold" else gpu(b + motion(case, t))
                    controls.append(
                        Control(previous, nxt, gpu(target(t)) if target else None)
                    )
                    previous = nxt
                terms = solver.step_many(state, controls, compute_last_energy=measure)
            assert state.frame == stride * (warmup + frame)
            ratio = model.edge_ratios(state.positions)
            contact = solver.body_query.query(state.positions, previous)
            gaps = (
                (
                    (state.positions[:, None] - contact.collision_points)
                    * contact.collision_normals
                )
                .sum(-1)
                .amin(dim=1)
            )
            x = state.positions
            row = dict(
                frame=frame,
                step=state.frame,
                phase=name,
                pins=len(ids),
                y_min=float(x[:, 1].min()),
                y_max=float(x[:, 1].max()),
                width=float(x[:, 0].max() - x[:, 0].min()),
                depth=float(x[:, 2].max() - x[:, 2].min()),
                rms_speed=float(state.velocity.square().sum(-1).mean().sqrt()),
                gap_mm=1000 * float(gaps.min()),
                contacts=int((gaps < phys.body_contact_radius + 0.0002).sum()),
                edge_p99=float(torch.quantile(ratio, 0.99)),
                edge_max=float(ratio.max()),
            )
            if measure:
                sample = dict(
                    **row, seconds=round(time.monotonic() - start, 3), energy=terms
                )
                info["samples"].append(sample)
                print(json.dumps(sample), flush=True)
            if not np.isfinite(row["edge_max"]) or row["edge_max"] > 5:
                raise RuntimeError(f"Unstable NeDO frame {row}")
            frames.append(x.cpu().numpy().copy())
            bodies.append(previous.cpu().numpy().copy())
            masks.append(mask)
            rows.append(row)
    info.update(
        status="complete" if n == 192 else "smoke",
        steps=state.frame,
        seconds=round(time.monotonic() - start, 3),
        min_gap_mm=min(r["gap_mm"] for r in rows),
        peak_edge_ratio=max(r["edge_max"] for r in rows),
        per_frame=rows,
    )
    np.savez(
        out / "states.npz",
        **asset,
        positions=np.stack(frames),
        body_positions=np.stack(bodies),
        body_faces=bf,
        pin_mask=np.stack(masks),
        times=np.arange(n) / FPS,
        fps=FPS,
        case=case,
        saved_steps=(np.arange(n) + warmup) * stride,
        checkpoint_sha256=info["checkpoint_sha256"],
    )
    traces = []

    def trace(label, unit, digits, key, scale=1):
        traces.append(
            dict(
                label=label,
                unit=unit,
                digits=digits,
                values=[r[key] * scale for r in rows],
            )
        )

    if case == "fold":
        trace("Width", "cm", 1, "width", 100)
        trace("Depth", "cm", 1, "depth", 100)
    else:
        trace("Lowest point", "cm", 1, "y_min", 100)
        trace("Depth", "cm", 1, "depth", 100)
    trace("RMS speed", "m/s", 3, "rms_speed")
    trace("Contact vertices", "vertices", 0, "contacts")
    trace("Minimum gap", "mm", 2, "gap_mm")
    trace("Edge ratio (p99)", "x", 3, "edge_p99")
    for file, data in [("metrics", info), ("traces", traces)]:
        (out / (file + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    print(
        "saved",
        out,
        "steps",
        state.frame,
        "minimum body gap (mm)",
        info["min_gap_mm"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rollout(args.case, args.out.resolve())

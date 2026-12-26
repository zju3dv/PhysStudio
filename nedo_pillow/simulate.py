"""Run a pillow dressing take with the installed NeDO Standalone checkpoint."""

import argparse
import ctypes
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

from pillow_asset import Asset, PATTERNS, FRAMES, FPS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def driver_version():
    version = ctypes.c_int()
    try:
        result = ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version))
    except (OSError, AttributeError):
        return 0
    return version.value if result == 0 else 0


def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def dump(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def summarize(rows):
    keys = [
        ("insertion_cm", "Insertion", "cm", 1),
        ("opening_cm", "Opening height", "cm", 1),
        ("skew_cm", "Seam skew", "cm", 1),
        ("contact_pct", "Near-core vertices", "%", 1),
        ("edge_p99", "Edge ratio (p99)", "×", 3),
        ("body_depth_mm", "Maximum penetration", "mm", 2),
        ("speed", "Mean cloth speed", "m/s", 3),
    ]
    return [
        dict(label=label, unit=unit, digits=digits, values=[r[k] for r in rows])
        for k, label, unit, digits in keys
    ]


def run(case, out):
    out.mkdir(parents=True, exist_ok=True)
    count = int(os.getenv("NEDO_FRAMES", FRAMES))
    sub = int(os.getenv("NEDO_SUBSTEPS", 12))
    warm = int(os.getenv("NEDO_WARMUP", 12))
    if not 1 <= count <= FRAMES or sub < 1 or warm < 0:
        raise ValueError("Invalid frame count, substeps or warmup")
    root = Path(os.environ["NEDO_ROOT"]).expanduser().resolve()
    sys.path.insert(0, str(root))
    import torch
    import nedo
    from nedo.config import (
        inference_weights,
        load_checkpoint,
        load_config,
        resolve_device,
    )
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    if Path(nedo.__file__).resolve().parent != root / "nedo":
        raise ImportError("Unexpected NeDO package, check NEDO_ROOT")
    device = resolve_device()
    driver = driver_version()
    # Warp conditional nodes need a CUDA 12.4+ driver. Older hosts use NeDO eager mode.
    graph = driver >= 12040 and os.getenv("NEDO_GRAPH", "1") == "1"
    checkpoint = root / "checkpoints/2026-12-05.pt"
    weights = inference_weights(load_checkpoint(checkpoint))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"], strict=True)

    a = Asset(case)
    p = a.p
    cfg = load_config(root / "config.yaml")
    material = replace(
        cfg.material,
        density=0.185,
        tri_ke=28.0,
        tri_ka=44.0,
        edge_ke=0.00032,
        friction=p.friction,
        cloth_friction=0.40,
    )
    physics = replace(
        cfg.physics,
        dt=1 / (sub * FPS),
        gravity=9.81,
        damping_rate=2.5,
        body_contact_radius=0.0045,
        body_contact_stiffness=1800.0,
        cloth_contact_radius=0.0028,
        cloth_contact_stiffness=1000.0,
    )
    options = replace(
        cfg.solver,
        iterations=int(os.getenv("NEDO_ITERS", 15)),
        dat=True,
        filter_rings=2,
        query_radius=0.009,
        reuse_contacts=True,
        cuda_graph=graph,
        graph_pair_reserve=(65536, 131072),
        grid_row_reserve=(256, 384),
    )
    meta = dict(
        case=case,
        fps=FPS,
        frames=count,
        warmup_frames=warm,
        substeps=sub,
        engine="nedo.solver.solver.Solver.step_many",
        checkpoint=checkpoint.name,
        checkpoint_sha256=sha(checkpoint),
        solver_sha256=sha(root / "nedo/solver/solver.py"),
        device=str(device),
        gpu=torch.cuda.get_device_name(device),
        cuda_driver=driver,
        torch=str(torch.__version__),
        adapter_sha256=sha(Path(__file__)),
        asset_sha256=sha(Path(__file__).with_name("pillow_asset.py")),
        network=weights["config"]["network"],
        pattern=asdict(p),
        vertices=len(a.rest),
        pin_count=len(a.pins),
        physics=asdict(physics),
        material=asdict(material),
        solver=asdict(options),
        status="running",
    )
    emit(meta)
    dump(out / "metrics.json", meta)

    def tensor(x, dtype=torch.float32):
        return torch.as_tensor(x, device=device, dtype=dtype).contiguous()

    rest, faces, bf = (
        tensor(a.rest),
        tensor(a.faces, torch.long),
        tensor(a.body_faces, torch.long),
    )

    def build(held):
        mask = np.zeros(len(a.rest), dtype=bool)
        if held:
            mask[a.pins] = True
        model = ModelBuilder(rest, faces, pinned=tensor(mask, torch.bool)).build(
            material, physics, filter_rings=options.filter_rings
        )
        return Solver(model, network, bf, config=options, prescribe_pins=False)

    start = time.monotonic()
    solver = build(True)
    initial = tensor(a.initial)
    state = State(initial.clone(), torch.zeros_like(initial))
    body = tensor(a.body(0))
    rows, cloth, cores, energies = [], [], [], []
    fixed = tensor(a.targets(0))
    with torch.no_grad():
        for i in range(min(0, 1 - warm), count):
            if i == p.release + 1:
                # Change the boundary mask only. Keep NeDO positions, velocity and optimizer history.
                state.collision_snapshot = None
                solver = build(False)
                emit(dict(released_at_step=state.frame))
            controls = []
            if i <= 0:
                controls = [Control(body, body, fixed)] * sub if warm else []
            else:
                times = [(i - 1 + j / sub) / FPS for j in range(1, sub + 1)]
                bodies = tensor(np.stack([a.body(t) for t in times]))
                pins = (
                    tensor(np.stack([a.targets(t) for t in times]))
                    if solver.has_pins
                    else None
                )
                for j in range(sub):
                    controls.append(
                        Control(body, bodies[j], pins[j] if pins is not None else None)
                    )
                    body = bodies[j]
            measure = i in (0, count - 1) or i % 12 == 0
            terms = solver.step_many(state, controls, compute_last_energy=measure)
            if measure:
                energies.append(dict(frame=i, step=state.frame, terms=terms))
            if i < 0:
                if i == 1 - warm:
                    emit(
                        dict(warmup_step=state.frame, seconds=time.monotonic() - start)
                    )
                continue
            t = i / FPS
            v = state.positions
            pos = v.cpu().numpy().copy()
            if not np.isfinite(pos).all():
                raise RuntimeError(f"Non-finite NeDO positions at frame {i}")
            cloth.append(pos)
            cores.append(body[: len(a.core)].cpu().numpy().copy())
            contact = solver.body_query.query(v, body)
            gaps = (
                (v[:, None] - contact.collision_points) * contact.collision_normals
            ).sum(-1)
            ratios = solver.model.edge_ratios(v)
            origin, rot = a.pose(t)
            local = (pos - origin) @ rot.T
            rim = local[a.rim]
            pin_error = (
                np.linalg.norm(pos[a.pins] - a.targets(t), axis=1).max()
                if solver.has_pins
                else 0.0
            )
            row = dict(
                frame=i,
                step=int(state.frame),
                time=t,
                held=solver.has_pins,
                insertion_cm=float((rim[:, 0].mean() + p.length / 2) * 100),
                opening_cm=float(np.ptp(rim[:, 1]) * 100),
                skew_cm=float((rim[0, 0] - rim[p.nz, 0]) * 100),
                contact_pct=float((gaps[:, 0] <= 0.005).float().mean() * 100),
                core_gap_mm=float(gaps[:, 0].min() * 1000),
                table_gap_mm=float(gaps[:, 1].min() * 1000),
                body_depth_mm=float((-gaps.min()).clamp_min(0) * 1000),
                pin_error_mm=float(pin_error * 1000),
                edge_p99=float(torch.quantile(ratios, 0.99)),
                edge_max=float(ratios.max()),
                speed=float(state.velocity.norm(dim=1).mean()),
            )
            rows.append(row)
            if measure or i == 1:
                emit(
                    dict(
                        **row, energy=terms, seconds=round(time.monotonic() - start, 2)
                    )
                )
    assert state.frame == (warm + count - 1) * sub
    peaks = {
        k: max(r[k] for r in rows)
        for k in ("edge_max", "edge_p99", "body_depth_mm", "pin_error_mm")
    }
    np.savez(
        out / "states.npz",
        case=case,
        positions=np.stack(cloth),
        faces=a.faces,
        body_positions=np.stack(cores),
        body_faces=a.body_faces[:-12],
        table=a.table,
        table_faces=a.body_faces[-12:] - len(a.core),
        rest=a.rest,
        grid=a.grid,
        rim=a.rim,
        pins=a.pins,
        held=np.array([r["held"] for r in rows]),
        fps=FPS,
        times=np.arange(count) / FPS,
        saved_steps=np.array([r["step"] for r in rows]),
        checkpoint_sha256=meta["checkpoint_sha256"],
    )
    dump(out / "traces.json", summarize(rows))
    meta.update(
        status="complete" if count == FRAMES else "smoke",
        steps=state.frame,
        seconds=time.monotonic() - start,
        peaks=peaks,
        per_frame=rows,
        energies=energies,
    )
    dump(out / "metrics.json", meta)
    emit(
        dict(
            status=meta["status"],
            steps=state.frame,
            frames=count,
            peaks=peaks,
            seconds=meta["seconds"],
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PATTERNS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.case, args.out.resolve())

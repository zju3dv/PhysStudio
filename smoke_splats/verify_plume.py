"""Read back particle histories and MAC snapshots and check the rendered solid directly.

Use the analytic sphere or Warp's closest-triangle and ray queries. These checks
do not evaluate the interpolated signed distance function used in advection.
"""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .boundary import Surface, vec
from .flow import initialize


@wp.kernel
def query_surface(
    x: wp.array(dtype=wp.vec3),
    mesh: wp.uint64,
    lo: wp.vec3,
    hi: wp.vec3,
    band: float,
    dist: wp.array(dtype=float),
):
    i = wp.tid()
    p = x[i]
    for j in range(3):
        if p[j] < lo[j] or p[j] > hi[j]:
            dist[i] = band
            return
    q = wp.mesh_query_point_sign_normal(mesh, p, band, 0.001)
    d = band
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        d = wp.length(p - cp) * q.sign
    else:
        # Check for deep penetration even when no close triangle is found.
        hit = wp.mesh_query_ray(mesh, p, wp.vec3(0.0, 0.0, 1.0), 3.0)
        if hit.result and hit.sign < 0.0:
            d = -band
    dist[i] = d


def geometry(run, meta):
    spec = meta["study"]
    if spec["scene"] == "sphere":
        center = torch.tensor([spec[k] for k in ("ox", "oy", "oz")], device="cuda")
        radius = spec["size"] * 0.5

        def separation(x):
            return torch.linalg.vector_norm(x - center, dim=1) - radius

        return separation, spec["oy"] + radius
    src = run / "surface.npz"
    if "surface_sha256" in meta:
        assert sha256(src.read_bytes()).hexdigest() == meta["surface_sha256"]
    with np.load(src) as data:
        wall = Surface(data)
        high = float(data["xyz"][:, 1].max())
    band = meta["h"] * 1.5
    low = wp.vec3(*(wall.x.amin(dim=0) - band).tolist())
    upper = wp.vec3(*(wall.x.amax(dim=0) + band).tolist())

    def separation(x):
        result = x.new_empty(len(x))
        wp.launch(query_surface, len(x), [vec(x), wall.id, low, upper, band, wp.from_torch(result)])
        return result

    return separation, high


def verify_fields(run, meta, fields, log):
    shape = meta["shape"]
    h = meta["h"]
    with np.load(run / "solid.npz") as state:
        inside = state["mask"]
    assert inside.dtype == np.bool_ and list(inside.shape) == shape
    left = [np.roll(inside, 1, axis=i) for i in range(3)]
    walls = int(sum(np.count_nonzero(side != inside) for side in left))
    assert walls == meta["boundary_faces"]
    assert abs(float(inside.sum()) * h**3 - meta["volume_solid"]) < 1.0e-8
    checks = []
    for frame in fields:
        with np.load(run / f"mac_{frame:04}.npz") as data:
            vel = data["u"]
            assert abs(float(data["h"]) - h) < 1.0e-9
            assert abs(float(data["time"]) - log[frame]["t"]) < 1.0e-8
        assert list(vel.shape) == [3] + shape and np.isfinite(vel).all()
        div = np.zeros(shape, dtype=np.float32)
        for i, v in enumerate(vel):
            assert not np.any(v[inside | left[i]])
            div += np.roll(v, -1, axis=i) - v
        rms = float(np.mean(div**2, dtype=np.float64) ** 0.5 / h)
        peak = float(np.max(np.abs(div)) / h)
        energy = float(np.sum(vel**2, dtype=np.float64) * 0.5 * h**3)
        assert abs(energy - log[frame]["energy"]) < 1.0e-6
        assert abs(rms - log[frame]["div_rms"]) < 1.0e-9
        assert abs(peak - log[frame]["div_max"]) < 1.0e-8
        checks.append(dict(index=frame, rms=rms, peak=peak, energy=energy, blocked_max=0.0))
    return checks


def audit(run):
    meta = json.loads((run / "settings.json").read_text())
    done = json.loads((run / "complete.json").read_text())
    log = [json.loads(v) for v in (run / "flow.jsonl").read_text().splitlines()]
    s = meta["study"]
    h = meta["h"]
    steps = s["substeps"]
    assert len(log) == done["frames"] and log[-1] == done["last"]
    assert done["steps"] == steps * len(log)
    if done["reason"] == "requested":
        assert len(log) == s["frames"]
    else:
        assert done["reason"] == "stencil_margin" and log[-1]["margin_cells"] < s["safety"]
    indices = [i for i in range(len(log)) if i % s["stride"] == 0 or i == len(log) - 1]
    checkpoints = [
        i
        for i in range(len(log))
        if s["save_flow"] and (i % s["save_flow"] == 0 or i == len(log) - 1)
    ]
    assert done["states"] == indices and done["fields"] == checkpoints
    for i, row in enumerate(log):
        assert row["index"] == i and abs(row["t"] - s["interval"] * (i + 1)) < 1.0e-8
        total = s["initial"] + s["rate"] * min((i + 1) * steps, ceil(s["stop"] / meta["dt"]))
        assert row["count"] == total and row["blocked_max"] == 0.0
        assert row["div_max"] < 0.003 and row["cfl"] < 0.95 and row["min_clearance"] > 0.0
    measure, top = geometry(run, meta)
    bb = torch.tensor(meta["shape"], device="cuda") * h * 0.5
    minimum = 10.0
    total = 0
    penetrations = 0
    first_contact = None
    peak_contact = 0
    qc = []
    for i in indices:
        with np.load(run / "centers" / f"{i:04}.npz") as data:
            xyz = data["xyz"]
        assert xyz.shape == (log[i]["count"], 3) and xyz.dtype == np.float32
        x = torch.from_numpy(xyz).cuda()
        d = measure(x)
        closest = float(d.min())
        count = int((d < 0.0).sum())
        near = int((d < h).sum())
        bound = float(((bb - x.abs().amax(0)) / h).min())
        assert abs(bound - log[i]["margin_cells"]) < 0.0001 and np.isfinite(closest)
        if near and first_contact is None:
            first_contact = i
        if i % 30 == 0 or i == indices[-1]:
            print(
                f"{run.name} {i:04} clearance/h {closest/h:.4f} inside {count} close {near}",
                flush=True,
            )
        peak_contact = max(near, peak_contact)
        total += len(x)
        penetrations += count
        minimum = min(minimum, closest)
        qc.append(
            dict(
                index=i,
                margin_cells=bound,
                clearance_clamped_to_band=closest,
                inside=count,
                near=near,
            )
        )
    above = float((x[:, 1] > top).float().mean())
    checks = verify_fields(run, meta, checkpoints, log)
    last = log[-1]
    info = dict(
        scene=s["scene"],
        shape=meta["shape"],
        boundary_faces=meta["boundary_faces"],
        saved_states=len(indices),
        frames=len(log),
        reason=done["reason"],
        last_count=last["count"],
        steps=done["steps"],
        max_saved_component_cfl=max(r["cfl"] for r in log),
        max_saved_divergence=max(r["div_max"] for r in log),
        max_saved_rms_divergence=max(r["div_rms"] for r in log),
        minimum_margin_cells=min(r["margin_cells"] for r in log),
        minimum_surface_distance=minimum,
        minimum_surface_distance_cells=minimum / h,
        penetrating_centers=penetrations,
        centers_checked=total,
        surface_top_y=top,
        final_fraction_above=above,
        first_saved_within_one_cell=first_contact,
        peak_centers_within_one_cell=peak_contact,
        guards=last["guards"],
        fallback=last["fallback"],
        guard_fraction=last["guards"] / last["particle_steps"],
        mac_checks=checks,
    )
    print(json.dumps(info, indent=2), flush=True)
    return dict(**info, frames_checked=qc)


def save(run, report):
    if report.exists():
        raise ValueError("Choose a fresh destination")
    data = audit(run)
    report.parent.mkdir(exist_ok=True, parents=True)
    with report.open("x") as dest:
        json.dump(data, dest, indent=2)
        dest.write("\n")
    if data["penetrating_centers"] or data["minimum_surface_distance"] <= 0.0:
        raise ValueError("Found centers inside the solid")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    initialize()
    save(a.study, a.report)

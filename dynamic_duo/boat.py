"""Measure motion and reaction loads from the two-body launch."""
import numpy as np


def audit(directory, count=None):
    """Read frozen positions and loads and measure thrust, drift and freeboard."""
    from pathlib import Path
    import json

    directory = Path(directory)
    cfg = json.loads((directory / 'config.json').read_text())
    with np.load(directory / 'static.npz') as geometry:
        prop = geometry['prop_ids']
        hull = np.unique(geometry['faces'][geometry['part'] == 0])
        x0 = geometry['rest']
        length = np.ptp(x0[hull, 0])
        rim = hull[x0[hull, 2] >= x0[hull, 2].min() + .093]
    n = cfg["frames"] if count is None else count
    if not 1 < n <= cfg["frames"]:
        raise ValueError("Invalid number of samples")
    frames = [directory / "frames" / f"{i:05d}.npz" for i in range(n)]
    records = (directory / "frames.jsonl").read_text().splitlines()[:n]
    assert len(records) == n
    logged = list(map(json.loads, records))
    steps = logged[-1]["step"]
    tables = list(map(json.loads, (directory / "steps.jsonl").read_text().splitlines()[:steps]))
    assert [r["step"] for r in tables] == list(range(1, steps + 1))
    assert all(r["finite"] and r["n"] == cfg["initial"] and r["min_J"] > 0 for r in logged)
    rows = []
    for path, record in zip(frames, logged):
        with np.load(path) as data:
            assert int(data["step"]) == record["step"] and float(data["t"]) == record["t"]
            a = data['A']
            u, _, vt = np.linalg.svd(a)
            rotation = u @ vt
            pitch = np.arcsin(rotation[2, 0])
            roll = np.arctan2(rotation[2, 1], rotation[2, 2])
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            xyz = data['fem']
            wall_gap = np.minimum(xyz.min(axis=0) - cfg["lower"], cfg["upper"] - xyz.max(axis=0))
            x = data['x_internal']
            v = data['v']
            thrust = data['contact'][prop].sum(axis=0) @ rotation[:, 0]
            center = data['com']
            stern = xyz[prop].mean(axis=0)
            behind = ((x[:, 0] < stern[0]) & (x[:, 0] > stern[0] - .08)
                      & (np.abs(x[:, 1] - stern[1]) < .12))
            peak = np.percentile(x[behind, 2], 99.9) if np.any(behind) else 0.
            jet = np.percentile(v[behind, 0], 1.) if np.any(behind) else 0.
            rows.append(dict(step=int(data['step']), time=float(data['t']),
                             center=center.tolist(), wall_gap=wall_gap.tolist(),
                             bow_clearance=float(cfg["upper"][0] - xyz[:, 0].max()),
                             pitch=float(np.degrees(pitch)),
                             yaw=float(np.degrees(yaw)), roll=float(np.degrees(roll)),
                             freeboard=float(xyz[rim, 2].min() - cfg['water_level']),
                             draft=float(cfg['water_level'] - xyz[hull, 2].min()),
                             prop_thrust_N=float(thrust), wake_crest=float(peak - cfg['water_level']),
                             jet_vx=float(jet), omega=float(data['omega'])))
    origin = rows[0]['center']
    distance = rows[-1]['center'][0] - origin[0]
    summary = dict(frames=len(rows), steps=len(tables), distance=distance,
                   distance_in_hull_lengths=float(distance / length),
                   max_drift=max(abs(r['center'][1] - origin[1]) for r in rows),
                   max_roll=max(abs(r['roll']) for r in rows),
                   max_yaw=max(abs(r['yaw']) for r in rows),
                   max_pitch=max(abs(r['pitch']) for r in rows),
                   min_freeboard=min(r['freeboard'] for r in rows),
                   peak_crest=max(r['wake_crest'] for r in rows),
                   jet_min_vx=min(r['jet_vx'] for r in rows),
                   mean_thrust_N=float(np.mean([r['prop_thrust_N'] for r in rows])),
                   max_omega=max(r['omega'] for r in rows),
                   peak_affine_error=max(r['affine_error'] for r in tables),
                   min_gap=min(r['min_gap'] for r in tables),
                   max_force_imbalance_N=max(r['force_balance'] for r in tables),
                   t_end=rows[-1]["time"], last_step=steps, dt_mpm=cfg["dt_mpm"],
                   min_wall_gap=np.min([r["wall_gap"] for r in rows], axis=0).tolist(),
                   final_bow_clearance=rows[-1]["bow_clearance"],
                   peak_speed=max(r["max_speed"] for r in logged),
                   min_J=min(r["min_J"] for r in logged), max_J=max(r["max_J"] for r in logged),
                   escaped=logged[-1]["escapes"], inversions=logged[-1]["inversions"],
                   peak_correction=max(r["max_correction"] for r in logged),
                   peak_corrected_count=max(r["external_count"] for r in logged),
                   max_fem_residual=max(r["fem_residual"] for r in tables),
                   max_particle_residual=max(r["particle_residual"] for r in tables),
                   fem_misses=sum(r["fem_residual"] >= .01 for r in tables),
                   particle_misses=sum(r["particle_residual"] >= .01 for r in tables),
                   max_newton=max(r["newton"] for r in tables),
                   max_cg=max(r["cg"] for r in tables),
                   peak_contacts=max(r["contacts"] for r in tables),
                   capped_particle_iterations=sum(r["particle_iters"] >= 160 for r in tables),
                   motor_work_J=cfg["h"] * sum(r["motor_torque"] * r["omega"] for r in tables),
                   turns=tables[-1]["theta"] / (2 * np.pi),
                   missed_steps=[r["step"] for r in tables if not r["converged"]],
                   unconverged=sum(not r["converged"] for r in tables))
    return dict(summary=summary, frames=rows)

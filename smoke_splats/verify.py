"""Audit saved divergence, kinetic energy and passive transport without rerunning the solver."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(run):
    settings = json.loads((run / "settings.json").read_text())
    study = settings["study"]
    h = settings["h"]
    rows = [json.loads(s) for s in (run / "flow.jsonl").read_text().splitlines()]
    done = json.loads((run / "complete.json").read_text())
    per_step = 2 * study["pairs"] // study["substeps"]
    assert len(rows) == study["frames"] and done["last"] == rows[-1]
    assert done["steps"] == len(rows) * study["substeps"]
    assert done["air_steps"] == study["preroll"] * study["substeps"]
    count = 0
    for i, row in enumerate(rows):
        for j in range(study["substeps"]):
            if (i * study["substeps"] + j) * settings["dt"] < study["stop"]:
                count += per_step
        assert row["index"] == i and row["count"] == count
        assert abs(row["t"] - (i + 1) * study["interval"]) < 1e-8
        assert (run / "centers" / f"{i:04}.npz").stat().st_size >= count * 14
    checks = []
    for path in sorted(run.glob("mac_*.npz")):
        i = int(path.stem.split("_")[1])
        with np.load(path) as state:
            field = state["u"]
            assert list(field.shape) == [3] + settings["shape"]
            assert abs(float(state["time"]) - rows[i]["t"]) < 1e-8
        diff = np.zeros(field.shape[1:], dtype=np.float32)
        for axis in range(3):
            diff += np.roll(field[axis], -1, axis=axis) - field[axis]
        rms = float(np.sqrt(np.mean(diff**2, dtype=np.float64)) / h)
        energy = float(np.sum(field**2, dtype=np.float64) * 0.5 * h**3)
        assert abs(rms - rows[i]["div_rms"]) < 1e-9
        assert abs(energy - rows[i]["energy"]) < 1e-6
        checks.append(dict(frame=i, energy=energy, rms=rms))
    with np.load(run / "centers" / f"{len(rows)-1:04}.npz") as particles:
        pos, speed = particles["xyz"], particles["speed"]
        assert pos.shape == (count, 3) and speed.shape == (count,)
        assert np.isfinite(pos).all() and np.isfinite(speed).all() and speed.min() >= 0
        sep = float(pos[::2, 1].mean() - pos[1::2, 1].mean())
        cross_up = float(np.mean(pos[::2, 1] > 2 * h))
        cross_down = float(np.mean(pos[1::2, 1] < -2 * h))
    return {
        "shape": settings["shape"],
        "frames": len(rows),
        "last_count": count,
        "max_saved_component_cfl": max(row["cfl"] for row in rows),
        "min_saved_margin_cells": min(row["margin_cells"] for row in rows),
        "max_saved_divergence": max(row["div_max"] for row in rows),
        "max_saved_rms_divergence": max(row["div_rms"] for row in rows),
        "cpu_field_checks": checks,
        "final_lower_source_fraction_above_two_cells": cross_up,
        "final_upper_source_fraction_below_minus_two_cells": cross_down,
        "final_mean_y_lower_minus_upper": sep,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = json.dumps(audit(args.run), indent=2)
    print(result)
    with args.output.open("x") as f:
        f.write(result + "\n")

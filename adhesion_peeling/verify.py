"""Check recorded adhesion areas, then inspect the sheet cache when present."""
from pathlib import Path
import hashlib
import json
import math
import sys


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify(folder):
    m = json.loads((folder / "metrics.json").read_text())
    name = m["scene"]
    steps = {"protector": 34, "tape": 36, "label": 72}[name]
    solver = Path(__file__).with_name("solve_label.py" if name == "label" else "solve.py")
    require(m["sha256"] == hashlib.sha256(solver.read_bytes()).hexdigest(), "Solver mismatch")
    require((m["frames"], m["fps"], m["substeps"], m["sweeps"]) == (144, 24, steps, 18),
            "Unexpected time base or integration settings")
    require((m["backend"], m["warp"], m["seed"]) == ("Warp cuda:0", "1.6.2", 821),
            "Unexpected backend or seed")
    area, roll, front = [m[k] for k in ("stuck_mm2", "roll_mm2", "front_samples")]
    for series in (area, roll, front):
        require(len(series) == 144 and all(math.isfinite(x) and x >= 0 for x in series),
                "Invalid time series")
    total = m["rest_area_mm2"]
    require(math.isfinite(total) and total > 0, "Invalid material area")
    require(all(a + r <= total + 1e-5 for a, r in zip(area, roll)), "Excess bonded area")
    require(m["min_support_gap_mm"] > -.01, "Support penetration")
    require(0 <= m["abs_strain_p99"] <= m["max_abs_strain"] < 1, "Invalid strain statistics")
    if name == "protector":
        require(area[0] > .9 * total and area[-1] == 0 and
                all(a >= b for a, b in zip(area, area[1:])), "Incomplete or reversed peel")
    else:
        require(area[-1] - area[0] > .22 * total, "Insufficient adhesive transfer")
    if name == "tape":
        require(roll[0] > 8200 and roll[0] - roll[-1] > 6000 and roll[-1] > 100,
                "Unexpected roll depletion")
        require(all(0 <= a - b < 900 for a, b in zip(roll, roll[1:])), "Irregular unwinding")
    if (folder / "states.npz").is_file():
        from verify_states import audit
        audit(folder)
    print(f"{name} passed, attached area {area[0]:.2f} to {area[-1]:.2f} mm²")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

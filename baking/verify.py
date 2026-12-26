"""Check the recorded thermal fields, geometry summaries and rupture history."""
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
    i = ("bread", "cookie", "pancake").index(name)
    solver = Path(__file__).with_name("solve_pancake.py" if i == 2 else "solve.py")
    require(m["source_sha256"] == hashlib.sha256(solver.read_bytes()).hexdigest(), "Solver mismatch")
    require((m["frames"], m["fps"], m["substeps"], m["grid"]) == (144, 24, 4, [216, 896]),
            "Unexpected time base or grid")
    require((m["device"], m["warp"], m["seed"]) == ("cuda:0", "1.6.2", 68122 + i),
            "Unexpected backend or seed")
    require(m["duration_s"] == (1500, 660, 105)[i], "Incorrect time compression")
    require(m["bubble_count"] == (0, 0, 265)[i], "Unexpected cavity count")
    controls = [m["controls"][k] for k in ("heat", "gas", "creep", "fracture")]
    require(all(0 <= x <= 1.2 for x in controls), "Invalid rate multiplier")
    rows = m["diagnostics"]
    require(len(rows) == 144, "Incomplete report")
    for f, row in enumerate(rows):
        require(row["frame"] == f and all(math.isfinite(x) for x in row.values()),
                f"Invalid diagnostics at frame {f}")
        require(min(row[k] for k in ("height_mm", "width_mm", "min_radial_step_mm",
                                     "mean_area_ratio")) > 0, f"Invalid geometry at frame {f}")
        require(0 <= row["area_closure_error"] < 1e-4, f"Area mismatch at frame {f}")
        require(all(-1e-5 <= row[k] <= 1.00001 for k in ("set", "water", "damage", "browning")),
                f"Invalid phase at frame {f}")
        require(all(0 < row[k] < 280 for k in ("skin_C", "bulk_C", "max_skin_C")),
                f"Invalid temperature at frame {f}")
        require(0 <= row["ruptures"] <= m["bubble_count"], "Invalid burst count")
        if f:
            prev = rows[f-1]
            require(row["set"] >= prev["set"] - 1e-6 and row["ruptures"] >= prev["ruptures"],
                    f"Reversed setting or burst count at frame {f}")
    if all(x == 1 for x in controls):
        first, last = rows[0], rows[-1]
        require(last["set"] > .9 and last["water"] < first["water"], "Insufficient setting")
        if name == "bread":
            require(last["height_mm"] > first["height_mm"] + 15, "No oven rise")
        elif name == "cookie":
            require(last["width_mm"] > first["width_mm"] + 15 and last["damage"] > .1,
                    "Insufficient spread or cracking")
        else:
            require(0 < rows[60]["ruptures"] < last["ruptures"], "Missing progressive bursts")
    print(f"{name} passed, final mean set fraction {rows[-1]['set']:.4f}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

"""Inspect pressure, controls and contact events from one suction report."""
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
    solver = Path(__file__).with_name("solve.py")
    require(m["solve_sha256"] == hashlib.sha256(solver.read_bytes()).hexdigest(), "Solver mismatch")
    require((m["frames"], m["fps"], m["substeps"], m["units"]) == (144, 24, 400, "SI"),
            "Invalid time base or units")
    require((m["device"], m["warp"]) == ("cuda:0", "1.6.2"), "Unexpected backend")
    events = {"glass": {"lift", "transported", "released", "vented_no_lift"},
              "repair": {"opened", "peel", "leaked", "vented_closed"},
              "hook": {"initial_hold", "dropped", "vented_falls_first", "lost_seal"}}
    expected = events[name] | {"finite", "positive_volume", "positive_absolute_pressure",
                               "vented_pressure_zero"}
    require(all(m["checks"].get(k) is True for k in expected), "A solver check failed")
    nominal, vented = m["nominal"], m["vented"]
    sweep = m["leak_sweep"]
    require(len(sweep) == len(m["leak_multipliers"]) == 30, "Incomplete leak sweep")
    for i, x in enumerate(m["leak_multipliers"]):
        require(math.isclose(x, .75 + .5 * i / 29), "Unexpected leak multiplier")
    for row in [nominal, vented, *sweep]:
        require(all(x is None or math.isfinite(x) for x in row.values()), "Invalid measurement")
        require(row["min_volume_m3"] > 0 and row["peak_vacuum_Pa"] < 101325,
                "Invalid chamber volume or pressure")
        for key, frame in row.items():
            if key.startswith("first_") and frame is not None:
                require(type(frame) is int and 0 <= frame < 144, "Invalid event index")
    require(vented["peak_vacuum_Pa"] == 0 and nominal["peak_vacuum_Pa"] > 5000,
            "Insufficient vacuum contrast")
    if name == "glass":
        require(nominal["max_height_m"] > .12 and vented["max_height_m"] < .001,
                "Unexpected lift")
        require(abs(nominal["end_u_m"] - .51) < .01 and abs(nominal["end_z_m"]) < .001,
                "Pane failed to settle at destination")
    elif name == "repair":
        require(nominal["peak_pitch_rad"] > .15 and nominal["peak_damage"] > .5 and
                vented["peak_pitch_rad"] < .005, "Unexpected peel response")
        require(nominal["first_large_gap_after_3s"] is not None, "No seal opening")
    else:
        gap = nominal["first_large_gap_after_3s"]
        drop = nominal["first_drop_frame"]
        early = vented["first_drop_frame"]
        require(None not in (gap, drop, early) and early <= 60 and early < gap <= drop and
                nominal["end_z_m"] < -.2, "Unexpected loss of support")
    print(f"{name} passed, peak pressure deficit {nominal['peak_vacuum_Pa']/1000:.3f} kPa")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

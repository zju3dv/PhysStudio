"""Simulate a displacement-controlled press in decimetres and seconds."""

import argparse
import json
from pathlib import Path

import numpy as np

PRESETS = json.loads(
    Path(__file__).with_name("presets.json").read_text(encoding="utf-8")
)


def ease(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def stroke(settings):
    """Return the whole stroke before slicing, including the release phase."""
    options = settings["stroke"]
    times = np.arange(settings["frames"]) / settings["fps"]
    top, low = options["top_dm"], options["low_dm"]
    stop, release = options["stop_s"], options["release_s"]
    return (
        top
        - (top - low) * ease((times - 0.15) / (stop - 0.15))
        + (top - low) * ease((times - release) / (5.97 - release))
    )


def copper_geometry():
    """Extrude unique hexagon edges into 17 independently moving sections."""
    side = 0.342
    a = 3**0.5 * side
    wall = 0.030
    points, indices, edges, unique = [], {}, [], set()

    def add(x, z):
        key = round(x, 6), round(z, 6)
        if key not in indices:
            indices[key] = len(points)
            points.append([x, z])
        return indices[key]

    for i in range(5):
        for k in range(4 - i % 2):
            x = (i - 2) * side * 1.5
            z = wall + a * (k + 0.5 + 0.5 * (i % 2))
            for j in range(6):
                angles = np.pi / 3 * np.array([j, j + 1])
                ends = np.stack(
                    [x + side * np.cos(angles), z + side * np.sin(angles)], 1
                )
                ids = [add(*q) for q in np.linspace(*ends, 5)]
                for start, end in zip(ids, ids[1:]):
                    key = tuple(sorted((start, end)))
                    if key not in unique:
                        unique.add(key)
                        edges.append((start, end))
    layers = 17
    section = np.array(points)
    count = len(section)
    p = np.vstack(
        [
            np.column_stack([section[:, 0], np.full(count, y), section[:, 1]])
            for y in np.linspace(-0.735, 0.735, layers)
        ]
    )
    x, y, z = p.T.copy()
    p[:, 0] += (
        0.006 * np.sin(7 * z + 2 * y) + 0.003 * np.sin(11 * y + 5 * x) + 0.012 * y * z
    )
    p[:, 1] += 0.004 * np.cos(4 * x + 6 * z)
    p[:, 2] += 0.004 * np.sin(9 * y + 2 * x) * np.sin(z * np.pi / (4 * a + 2 * wall))
    return p, np.array(edges), layers


def can_geometry():
    """Seed buckling with a shallow dent, uneven walls and small ovality."""
    row, layers = 68, 51
    a, z = np.meshgrid(
        np.arange(row) * 2 * np.pi / row, np.linspace(0.078, 2.613, layers)
    )
    rad = 0.817 - 0.149 * ease((z - 2.39) / 0.222) - 0.109 * ease((0.202 - z) / 0.128)
    shell = np.sin(np.linspace(0, np.pi, layers))[:, None]
    rad += shell * (
        0.004 * np.cos(5 * a + 7 * z)
        + 0.006 * np.sin(2 * a - 5 * z)
        + 0.003 * np.sin(9 * a + 11 * z)
        - 0.044 * np.exp(-(((z - 0.73) / 0.13) ** 2) - ((a - 4.36) / 0.4) ** 2)
    )
    p = np.stack([rad * np.cos(a), rad * np.sin(a), z], -1).reshape(-1, 3)
    ids = np.arange(row)
    return p, np.stack([ids, np.roll(ids, -1)], -1), layers


def simulate(scene, frames=180):
    settings = PRESETS[scene]
    if not 1 <= frames <= settings["frames"]:
        raise ValueError(f"frames must be between 1 and {settings['frames']}")
    gap = stroke(settings)
    if scene == "porcelain":
        from .fracture import porcelain

        return porcelain(settings, gap, frames)

    from .warp_shell import simulate as solve_shell

    is_can = scene == "can"
    p, edges, layers = can_geometry() if is_can else copper_geometry()
    row = len(p) // layers
    e = np.vstack([edges + i * row for i in range(layers)]).astype(np.int32)
    gap = gap[:frames]
    positions, diag, strain = solve_shell(p, e, layers, gap, is_can, settings)
    result = dict(
        gap=gap, load=diag[:, 0], metric=diag[:, 1], error=diag[:, 2], strain=strain
    )
    if is_can:
        result["p"] = positions.reshape(frames, layers, row, 3)
    else:
        result.update(p=positions, edges=edges, layers=np.array([layers]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=PRESETS)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--frames", type=int, default=180, help="First N frames of a six-second run"
    )
    args = parser.parse_args()
    settings = PRESETS[args.scene]
    if not 1 <= args.frames <= settings["frames"]:
        parser.error(f"--frames must be between 1 and {settings['frames']}")
    data = simulate(args.scene, args.frames)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError("Non-finite state")
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out / "state.npz", **data)
    times = np.arange(args.frames) / settings["fps"]
    np.savetxt(
        args.out / "history.csv",
        np.stack([times, data["gap"], data["load"], data["metric"]], 1),
        delimiter=",",
        header="time_s,gap_dm,reaction_solver_units,metric",
        comments="",
    )
    config = dict(settings, name=args.scene, frames=args.frames, units="dm")
    (args.out / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

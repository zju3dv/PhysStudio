"""Check a press solver cache, including runs ending before platen contact."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .cases import PRESETS, stroke


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def first_true(mask):
    frames = np.flatnonzero(mask)
    return int(frames[0]) if frames.size else None


def shell_bounds(name, state, report):
    """Compare all horizontal, vertical and diagonal links to the first state."""
    frames = report["frames"]
    can = name == "can"
    layers = 51 if can else 17
    row = 68 if can else 267
    p = state["p"].reshape(frames, layers * row, 3)
    q = p.reshape(frames, layers, row, 3)
    if can:
        edges = [
            np.roll(q, -1, axis=2) - q,
            np.diff(q, axis=1),
            np.roll(q[:, 1:], -1, axis=2) - q[:, :-1],
        ]
        top = np.maximum(q[:, -1, :, 2].mean(1) + 0.081, p[:, :, 2].max(1) + 0.013)
        bottom = np.minimum(q[:, 0, :, 2].mean(1) - 0.078, p[:, :, 2].min(1) - 0.013)
    else:
        i, j = state["edges"].T
        edges = [
            q[:, :, i] - q[:, :, j],
            np.diff(q, axis=1),
            q[:, 1:, i] - q[:, :-1, j],
            q[:, 1:, j] - q[:, :-1, i],
        ]
        top = p[:, :, 2].max(1) + 0.03
        bottom = p[:, :, 2].min(1) - 0.03
        delta = q[:, 0] - q[:, -1]
        report["front_back_relative_warp_dm"] = float(np.abs(delta - delta[0]).max())
    lengths = np.hstack([np.linalg.norm(a, axis=-1).reshape(frames, -1) for a in edges])
    require(lengths.min() > 0, "Collapsed shell edge")
    drift = np.abs(lengths / lengths[0] - 1)
    report["abs_edge_change_from_frame0_p50_p99_max"] = np.percentile(
        drift, [50, 99, 100]
    ).tolist()
    report["initial_rest_max_error"] = float(state["error"].max())
    report["mean_hinge_change_rad"] = float(state["metric"][-1])
    report["min_center_distance_dm"] = float(
        min(cKDTree(x).query(x, k=2)[0][:, 1].min() for x in p)
    )
    report["ram_overlap_dm"] = float(max(0, (top - state["gap"]).max()))
    require(report["ram_overlap_dm"] < 1e-4, "Shell crosses upper platen")
    require(report["initial_rest_max_error"] < 0.5, "Excessive shell stretch")
    return bottom, top


def porcelain_bounds(state, report):
    """Verify one-way damage against the per-bond event log and test visible cells."""
    count = int(state["bonds"][0])
    step = state["breakstep"]
    metric = state["metric"]
    clock = np.rint(state["physical_time"] * PRESETS["porcelain"]["steps_per_second"])
    require(len(step) == count == len(state["pairs"]), "Inconsistent bond arrays")
    require(np.all(np.diff(clock) > 0), "Non-monotonic integration clock")
    failed = (step[None, :] >= 0) & (step[None, :] <= clock[:, None])
    require(
        np.array_equal(failed.sum(axis=1), metric),
        "Break counts disagree with bond log",
    )
    report["bonds_initial_final_broken"] = [count, int(metric[-1])]
    report["first_break"] = first_true(metric > 0)
    report["max_internal_contact_overlap_dm"] = float(state["penetration"].max())
    pose = state["pose"]
    indices = np.repeat(np.arange(pose.shape[1]), 2 * state["counts"])
    quat = pose[:, :, 3:].reshape(-1, 4)
    require(
        np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4),
        "Non-unit shard rotation",
    )
    rotations = Rotation.from_quat(quat).as_matrix().reshape(len(pose), -1, 3, 3)
    p = (
        np.einsum("fijk,ik->fij", rotations[:, indices], state["cells"])
        + pose[:, indices, :3]
    )
    inside = np.linalg.norm(p[:, :, :2], axis=2) < 2.11
    clearance = state["gap"][:, None] - np.where(inside, p[:, :, 2], 0)
    report["mesh_clearance_min_dm"] = float(clearance.min())
    require(clearance.min() > -0.03, "Visible fragments cross the ram by over 3 mm")
    return p[:, :, 2].min(1), p[:, :, 2].max(1)


def check_state(name, state):
    require(name in PRESETS, f"Unknown scene {name}")
    for key, array in state.items():
        require(
            array.size and np.isfinite(array).all(), f"Empty or non-finite array {key}"
        )
    gap = state["gap"]
    frames = len(gap)
    settings = PRESETS[name]
    require(1 <= frames <= settings["frames"], "Invalid frame count")
    for key in ("gap", "load", "metric"):
        require(state[key].shape == (frames,), f"Invalid shape for {key}")
    require(np.all(state["load"] >= 0), "Unilateral reaction must be nonnegative")
    report = dict(
        frames=frames, min_gap_dm=float(gap.min()), peak_frame=int(gap.argmin())
    )
    expected = stroke(settings)
    if name == "porcelain":
        bottom, top = porcelain_bounds(state, report)
        clock = np.rint(state["physical_time"] * settings["steps_per_second"])
        expected = np.interp(
            clock / settings["substeps"], np.arange(len(expected)), expected
        )
    else:
        bottom, top = shell_bounds(name, state, report)
    require(np.allclose(gap, expected[:frames], atol=1e-7), "Platen schedule changed")
    contact = first_true(state["load"] > 1e-6)
    report["first_load_frame"] = contact
    before = None if contact is None else float(top[max(0, contact - 1)])
    report["heights_dm_start_contact_peak_end"] = [
        float(top[0]),
        before,
        float(top[gap.argmin()]),
        float(top[-1]),
    ]
    report["floor_overlap_dm"] = float(max(0, -bottom.min()))
    report["max_reaction_raw"] = float(state["load"].max())
    require(
        report["floor_overlap_dm"] < (0.03 if name == "porcelain" else 1e-4),
        "Excessive floor overlap",
    )
    if frames == settings["frames"]:
        require(contact is not None, "No contact in full run")
        require(state["metric"][-1] > 0, "No irreversible deformation in full run")
        require(top[-1] < 0.8 * top[0], "Expected residual height loss after release")
    return report


def audit(directory):
    directory = Path(directory)
    config = directory / "config.json"
    settings = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    with np.load(directory / "state.npz", allow_pickle=False) as cache:
        report = check_state(settings.get("name", directory.name), dict(cache))
    require(
        report["frames"] == settings.get("frames", report["frames"]), "Incomplete cache"
    )
    (directory / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="+", type=Path)
    args = parser.parse_args()
    for directory in args.directory:
        print(json.dumps(audit(directory), indent=2))


if __name__ == "__main__":
    main()

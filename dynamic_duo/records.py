"""Audit recorded states, solver ledgers and source fingerprints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ff(*args):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    return subprocess.run(list(map(str, args)), env=env, check=True, stdout=subprocess.PIPE).stdout


def audit_sim(sim, indices):
    conf = json.loads((sim / "config.json").read_text())
    end = indices[-1] + 1
    assert 0 <= indices[0] < end <= conf["frames"]
    if end == conf["frames"]:
        assert (sim / "complete.json").exists()
    samples = list(map(json.loads, (sim / "frames.jsonl").read_text().splitlines()[:end]))
    assert len(samples) == end
    steps = list(
        map(json.loads, (sim / "steps.jsonl").read_text().splitlines()[: samples[-1]["step"]])
    )
    assert len(steps) == samples[-1]["step"] and all(
        r["step"] == j + 1 for j, r in enumerate(steps)
    )
    if end == conf["frames"]:
        assert len(steps) == conf["steps"]
    for i, r in enumerate(samples):
        assert i == r["frame"] and r["finite"] and not (r["escapes"] or r["inversions"])
        assert r["min_J"] > 0 and (i == 0 or r["t"] > samples[i - 1]["t"])
        assert abs(r["t"] - r["step"] * conf["h"]) < 1e-10
    assert all(r["min_gap"] > 0 or r["min_gap"] == -1 for r in steps)
    assert max(r["force_balance"] for r in steps) < 1.0e-7
    if conf.get("model") == "journal_bearing":
        for key in (
            "radial_gap",
            "axial_gap",
            "hull_clearance",
            "blade_stop_clearance",
            "blade_shaft_clearance",
        ):
            assert min(r[key] for r in steps) > 0, key
        assert min(min(r["wall_gap"]) for r in samples) > 0
    for file, h in conf["source_sha256"].items():
        assert digest(sim / "source" / file) == h
    return dict(
        simulation=str(sim.resolve()),
        cfg=conf,
        steps=len(steps),
        checked_prefix_frames=end,
        sample_range=[samples[i]["t"] for i in (indices[0], indices[-1])],
        mass_kg=samples[-1]["total_mass"],
        n=samples[-1]["n"],
        max_speed=max(r["max_speed"] for r in samples),
        peak_contacts=max(r["contacts"] for r in steps),
        min_gap=min([r["min_gap"] for r in steps if r["min_gap"] >= 0], default=None),
        max_force_imbalance=max(r["force_balance"] for r in steps),
        tolerance_misses=sum(not r["converged"] for r in steps),
        max_fem_residual=max(r["fem_residual"] for r in steps),
        max_particle_residual=max(r["particle_residual"] for r in steps),
        max_external_correction=max(r["max_correction"] for r in samples),
        max_corrected_count=max(r["external_count"] for r in samples),
    )

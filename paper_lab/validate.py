"""Inspect saved paper geometry and release histories using NumPy."""

import json
from pathlib import Path
import sys

import numpy as np


def validate(scene, cache):
    with np.load(cache / "states.npz") as data:
        xyz = data["xyz"]
        frames = {"airplane": 360, "tear": 168, "tissue": 288}[scene]
        assert len(xyz) == frames and int(data["fps"]) == 24
        assert np.isfinite(xyz).all()
        report = dict(scene=scene, frames=frames, min_z_mm=float(xyz[..., 2].min()))
        if scene == "airplane":
            tri = data["tri"]
            assert xyz.shape == (360, 20, 3) and tri.shape == (18, 3)
            a, b, c = xyz[:, tri].astype(float).transpose(2, 0, 1, 3)
            areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
            error = abs(areas.sum(axis=1) - 210 * 297).max()
            assert error < 0.1 and report["min_z_mm"] > -0.01
            assert np.all(data["angle"][:, :4].max(axis=0) > 3.14158)
            report.update(max_area_error_mm2=float(error))
        else:
            opened = data["opened"].astype(int)
            assert opened.shape == (frames, 45 if scene == "tear" else 49)
            assert np.all(opened[0] == 0) and np.all(opened[-1] == 1)
            assert np.all(np.diff(opened, axis=0) >= 0)
            assert np.all(np.diff(opened, axis=1) <= 0)
            start = int(np.flatnonzero(opened[:, 0])[0])
            end = int(np.flatnonzero(opened[:, -1])[0])
            report.update(first_open=start, separated=end, bonds=opened.shape[1])
            if scene == "tissue":
                above = xyz[..., 2].reshape(frames, -1).min(axis=1) > 89
                clear = int(np.flatnonzero(above)[0])
                assert clear < start
                report.update(first_frame_above_lid=clear)
    (cache / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    validate(sys.argv[1], Path(sys.argv[2]))

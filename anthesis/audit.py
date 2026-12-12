"""Inspect growth invariants and project all petals and reproductive organs into the camera."""
from pathlib import Path
import numpy as np
import json
from .camera import camera
from .geometry import botanical, unit


def check(path, step=1):
    c = json.loads((path / "config.json").read_text())
    k = c["case"]
    A = dict(np.load(path / "states.npz"))
    assert all(np.isfinite(v).all() for v in A.values())
    assert (np.diff(A["time"]) > 0).all()
    assert 0 <= A["pressure"].min() <= A["pressure"].max() <= 1.0001
    for field in ["grow", "apex"]:
        assert np.min(np.diff(A[field], axis=0)) >= -1.0e-6
    t = A["angle"]
    assert np.max(A["residual"]) < 1.0e-4
    assert np.min(A["rz"][..., 0]) > 0.0
    lengths = np.linalg.norm(np.diff(A["rz"], axis=2), axis=-1)
    target = (
        A["params"][None, :, 3, None]
        * A["size"][:, None, None]
        * (0.86 + 0.14 * A["grow"])
        / c["segments"]
    )
    error = float(np.max(abs(lengths - target)))
    assert error < 0.0001
    assert np.max(abs(A["rotation"].transpose(0, 2, 1) @ A["rotation"] - np.eye(3))) < 1.0e-10
    frames = []
    previous = None
    disp = []
    for i in sorted(set(range(0, c["frames"], step)) | {c["frames"] - 1}):
        parts = botanical(c, A, i)
        target, eye, width = camera(A, i, k)
        right = unit(np.cross([0, 0, 1], eye))
        up = np.cross(eye, right)
        points = np.concatenate(
            [
                v.reshape(-1, 3)
                for name in (k, "pollen", "stigma", "filament", "pistil")
                for v, _ in parts.get(name, [])
            ]
        )
        assert np.isfinite(points).all()
        p = points * 0.01 - target
        z = width * 74 / 36 - p @ eye
        assert z.min() > 0
        xy = (p @ np.column_stack([right, up * (16 / 9)])) * 74 / 36 / z[:, None]
        margin = np.r_[xy.min(0) + 0.5, 0.5 - xy.max(0)]
        frames.append([i, *margin.tolist()])
        if previous is not None:
            disp.append(float(np.max(np.linalg.norm(xy - previous, axis=1))))
        previous = xy
    amin = int(np.argmin(np.min(np.array(frames)[:, 1:], axis=1)))
    result = dict(
        length_error_mm=error,
        closest_frame=frames[amin][0],
        margin_lbrt=np.min(np.array(frames)[:, 1:], axis=0).tolist(),
        max_screen_displacement=max(disp),
        stride=step,
        frames=frames,
    )
    print(k, {x: v for x, v in result.items() if x != "frames"}, flush=True)
    return result


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        path = Path(path)
        r = check(path)
        (path / "camera_audit.json").write_text(json.dumps(r, indent=2))

"""Integrity checks shared by simulation, surface reconstruction and rendering."""
from hashlib import sha256
import json

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def settings(path, options):
    if path.exists():
        if json.loads(path.read_text()) != options:
            raise ValueError(f"Input or settings changed. Choose a fresh directory for {path}")
    else:
        write(path, options)


def audit(root, scene):
    sim = root / "simulation"
    cfg = json.loads((sim / "config.json").read_text())
    if cfg["name"] != scene or not 1 <= cfg["frames"] <= 144:
        raise ValueError("Recording does not match the requested shot")
    records = [json.loads(line) for line in (sim / "metrics.jsonl").read_text().splitlines()]
    frames = cfg["frames"]
    if len(records) != frames or len(list((sim / "frames").glob("*.npz"))) != frames:
        raise ValueError("Incomplete recording")
    with np.load(sim / "initial.npz") as data:
        birth = data["birth"]
        foam = data["rho"] < 2
    if np.any(np.diff(birth) < 0):
        raise ValueError("Births must be ordered")
    fingerprints = []
    row_error = det_error = 0.0
    for i, info in enumerate(records):
        path = sim / "frames" / f"{i:04d}.npz"
        end = (i + 1) * cfg["stride"]
        n = np.searchsorted(birth, end)
        steps = info["transport_steps"]
        if info["i"] != i or info["n"] != n or len(steps) != cfg["stride"]:
            raise ValueError(f"Frame {i} has an incomplete step log")
        for j, (step, active, iters, error) in enumerate(steps, end - cfg["stride"]):
            if step != j or active != np.searchsorted(birth, j, side="right") or iters < 1:
                raise ValueError(f"Invalid transport step {step}")
            if not 0 <= error <= cfg["sinkhorn_tol"]:
                raise ValueError(f"Transport residual {error} at step {step}")
            row_error = max(row_error, error)
        with np.load(path) as data:
            for key in ("x", "v", "fe", "scale", "affine", "J"):
                values = data[key]
                if len(values) != n or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key} in {path}")
            if data["J"].min() <= 0 or data["scale"].min() <= 0:
                raise ValueError(f"Nonpositive volume or scale in {path}")
            mask = foam[:n]
            error = np.abs(np.linalg.det(data["fe"][mask].astype(float)) - data["J"][mask]).max()
            det_error = max(det_error, float(error))
        fingerprints.append(digest(path))
    if det_error >= 1e-4 or len(set(fingerprints)) != frames:
        raise ValueError("Deformation determinant mismatch or repeated states")
    report = dict(
        scene=scene,
        frames=frames,
        steps=frames * cfg["stride"],
        max_transport_error=row_error,
        max_det_error=det_error,
        config=digest(sim / "config.json"),
        initial=digest(sim / "initial.npz"),
        frame_sha256=fingerprints,
    )
    write(root / "audit.json", report)
    return cfg

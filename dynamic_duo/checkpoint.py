"""Restore an interrupted simulation from its last complete recorded sample."""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import warp as wp

from .records import digest


def restore(m, data):
    m.add(data["x_internal"], data["v"])
    fields = {"C": m.C, "J": m.J, "log_j": m._s.log_j}
    if m.material == "sand":
        fields.update(F=m.F, stress=m._s.stress)
    for name, dst in fields.items():
        array = wp.array(data[name], dtype=dst.dtype, device=m.device)
        if len(array) != m.n:
            raise ValueError(f"Checkpoint has inconsistent {name}")
        wp.copy(dst, array, count=m.n)


def recover(c, out, schedule):
    if (out / "complete.json").exists():
        raise FileExistsError("Already complete")
    for name, expected in c["source_sha256"].items():
        if (
            digest(out / "source" / name) != expected
            or digest(Path(__file__).with_name(name)) != expected
        ):
            raise RuntimeError(f"Cannot resume with changed solver: {name}")
    frames = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
    if not 0 < len(frames) <= len(schedule):
        raise ValueError("No usable saved sample")
    if any((r["frame"], r["step"]) != (i, schedule[i]) for i, r in enumerate(frames)):
        raise ValueError("Non-contiguous frame ledger")
    step = int(schedule[len(frames) - 1])
    expected = [f"{i:05d}.npz" for i in range(len(frames))]
    if sorted(p.name for p in (out / "frames").glob("?????.npz")) != expected:
        raise RuntimeError("Frame files disagree with the recording log")
    with np.load(out / "frames" / expected[-1]) as state:
        if int(state["step"]) != step or len(state["v"]) != frames[-1]["n"]:
            raise ValueError("Invalid checkpoint")
    path = out / "steps.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    if len(lines) < step or any(
        json.loads(row)["step"] != i + 1 for i, row in enumerate(lines[:step])
    ):
        raise ValueError("Incomplete step ledger")
    if len(lines) > step:
        backup = out / f"partial_steps_{time.time_ns()}.jsonl"
        shutil.copyfile(path, backup)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(lines[:step]))
        tmp.replace(path)
    return frames, step

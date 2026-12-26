"""Check the archived machine trajectory, drive pairing and bearing residual."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from puzzle import FPS, FRAMES, HOME, IDENTITY, PITCH, NAMES, commit, plan, split, turn


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder):
    meta = json.loads((folder / "metrics.json").read_text())
    state = folder / "state.npz"
    with np.load(state, allow_pickle=False) as archive:
        P, Q, jaws, T = [archive[k].astype(float) for k in ("p", "Q", "robot", "trace")]
    moves, scramble, first, period, home, p, q, grid = plan("robot")
    m = len(moves)
    sub = 96
    dt = 1 / (FPS * sub)
    check(meta["scene"] == "robot" and meta["known_inverse"] == moves and
          meta["scramble"] == scramble and meta["solved"], "Unexpected robot run")
    check(P.shape == (FRAMES, 26, 3) and Q.shape == (FRAMES, 26, 3, 3) and
          jaws.shape == (FRAMES, 6, 2) and T.shape == (2*m, period*sub+1, 6),
          "Wrong archive dimensions")
    check(all(np.isfinite(x).all() for x in (P, Q, jaws, T)), "Nonfinite archive")
    check(abs(meta["dt_seconds"] - dt) < 1e-12, "Wrong time step")
    angle, speed, torque, load, drive, gap = T.transpose(2, 0, 1)
    check(not np.any(T[m:, :, :3]), "Frictionless controls moved")
    check(np.array_equal(T[:m, :, 3:], T[m:, :, 3:]), "Control drives differ")
    check(np.allclose(load, np.maximum(-gap, 0)*4400*4, rtol=2e-6, atol=1e-7),
          "Unexpected normal force")
    check(np.all(abs(torque) <= .89*PITCH*load+1e-7) and not np.any(torque[load == 0]),
          "Torque outside traction bounds")
    drag = .010*np.sin(4*angle[:, :-1]) + .00051*speed[:, :-1] + .0022*np.tanh(speed[:, :-1]/.8)
    inertia = (.086/26)*(12+9/6)*PITCH**2
    residual = inertia*np.diff(speed, axis=1)/dt + drag - torque[:, 1:]
    check(np.max(abs(residual)) < 2e-7 and
          np.max(abs(np.diff(angle, axis=1)-dt*speed[:, 1:])) < 2e-7,
          "Bearing update inconsistent with logged state")
    history = [int(np.count_nonzero(grid != home))]
    offsets = np.zeros(6)
    for j, move in enumerate(moves):
        face = NAMES.index(move[0])
        quarter = split(move)[1]*np.pi/2
        check(abs(angle[j, -1] - quarter) < .005 and abs(speed[j, -1]) < .15,
              f"Move {j+1} failed to settle")
        a = first+j*period
        # The initial row is the unloaded integrator state. Compare all subsequent samples.
        step = np.arange(1, period)*sub
        check(np.allclose(jaws[a+1:a+period, face, 0]-offsets[face], drive[j, step],
                          atol=1e-6, rtol=0), f"Rotary drive mismatch in move {j+1}")
        check(np.allclose(jaws[a+1:a+period, face, 1], gap[j, step], atol=1e-7, rtol=0),
              f"Jaw stroke mismatch in move {j+1}")
        offsets[face] += quarter
    check(np.allclose(jaws[:, ::2, 1], jaws[:, 1::2, 1], atol=1e-9, rtol=0),
          "Opposed chucks lost alignment")
    j = 0
    for f in range(FRAMES):
        if j < m and f == first+(j+1)*period:
            p, q, grid = commit(p, q, grid, moves[j])
            history.append(int(np.count_nonzero(grid != home)))
            j += 1
        t = f-first-j*period
        x, R = turn(p, q, moves[j], angle[j, t*sub]) if j < m and t >= 0 else (p, q)
        check(np.allclose(P[f], x*PITCH, atol=1e-8, rtol=0) and
              np.allclose(Q[f], R, atol=1e-6, rtol=0), f"Cubie mismatch at frame {f}")
    check(j == m and history == meta["facelets_misplaced"] and np.array_equal(grid, home)
          and np.array_equal(p, HOME) and np.array_equal(q, IDENTITY), "Final state mismatch")
    return dict(scene="robot", frames=FRAMES, substeps_per_frame=sub, facelets_misplaced=history,
                puzzle_trace_verified=True, opposed_chucks_verified=True,
                frictionless_max_rad=float(abs(angle[m:]).max()),
                max_bearing_residual_Nm=float(abs(residual).max()),
                state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                scope="Cached states and chuck commands. No CAD interference or hardware tests.")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "robot":
        raise SystemExit("Usage: python verify.py robot OUTPUT_DIRECTORY")
    directory = Path(sys.argv[2])
    report = json.dumps(verify(directory), indent=2, allow_nan=False)
    (directory / "geometry.json").write_text(report + "\n")
    print(report)

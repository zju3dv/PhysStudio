"""Orbit snapshots and the characteristic solution of circular disk transport."""
import numpy as np
import warp as wp
from . import HERE, PRESETS
import hashlib, json
from scipy.ndimage import gaussian_filter

NR, NA = 1024, 2048


@wp.kernel
def advection(
    rings: wp.array2d(dtype=float), out: wp.array2d(dtype=float), clock: float, sign: float
):
    j, i = wp.tid()
    r = 6.0 * wp.exp((float(j) + 0.5) * 1.79175946923 / 1024.0)
    # d(phi)/d(t/M) = (R/M)^(-3/2), with R the circumferential radius.
    w = sign / (r * wp.sqrt(r))
    x = float(i) - clock * w * (2048.0 / 6.28318530718)
    ix = int(wp.floor(x))
    f = x - float(ix)
    lo = ix & 2047
    hi = (ix + 1) & 2047
    out[j, i] = rings[j, lo] * (1.0 - f) + rings[j, hi] * f


def disk(seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((NR, NA), np.float32)
    for height, width, amp in [
        (76, 155, 0.54),
        (30, 86, 0.48),
        (12, 60, 0.42),
        (5, 32, 0.37),
        (2.4, 18, 0.27),
        (0.9, 8, 0.20),
        (0.48, 3, 0.12),
    ]:
        a = gaussian_filter(
            rng.standard_normal(x.shape, dtype=np.float32), (height, width), mode="wrap"
        )
        x += amp * a / a.std()
    return x


def packet(k):
    c = dict(PRESETS[k], case=k)
    if c["frames"] < 2:
        raise ValueError("At least two frames required")
    f = np.linspace(0, 1, c["frames"])
    smooth = f * f * (3 - 2 * f)
    mix = lambda key, t: smooth * 0 + c[key][0] + np.diff(c[key])[0] * t
    # Newtonian circular two-body solution in barycentric coordinates.
    a = c["separation"]
    m1, m2 = c["masses"]
    M = m1 + m2
    clock = f
    pos = np.zeros((len(f), 2, 3))
    vel = np.zeros_like(pos)
    if a:
        omega = np.sqrt(M / a**3)
        # Time remapping preserves the orbit and slows the final lens transit.
        clock = 1 - (1 - f) ** 2 * (1 + 1.04 * f)
        phi = mix("phase", clock)
        c["duration"] = float((phi[-1] - phi[0]) / omega)
        rel = a * np.stack([np.sin(phi), np.cos(phi), np.zeros_like(phi)], 1)
        pos[:, 0] = -m2 / M * rel
        pos[:, 1] = m1 / M * rel
        vel[:, :, 0] = pos[:, :, 1] * omega
        vel[:, :, 1] = -pos[:, :, 0] * omega
    orbit = 0.64 * smooth + 0.36 * f
    if k == "caustic":
        # Finite sweep across a fixed source direction with a slow central passage.
        q = (np.arange(len(f)) - len(f) // 2) / (len(f) // 2)
        orbit = 0.5 + 0.5 * (0.38 * q + 1.54 * q**3 - 0.92 * q**5)
    az, el, roll = [np.deg2rad(mix(key, orbit)) for key in ["azimuth", "elevation", "roll"]]
    field = mix("field", smooth)
    if k == "binary":
        # Pull in during conjunction. The projected orbit is narrowest here.
        field -= 22 * np.cos(phi) ** 6
        el += np.deg2rad(5 * np.sin(np.pi * clock))
    if k == "caustic":
        field = mix("field", np.sin(np.pi * f) ** 2)
    camera = np.array([az, el, roll, field]).T
    t = (clock - 0.5) * c["duration"]
    return c, dict(time=t, centers=pos, velocities=vel, camera=camera)


def save(k, root):
    c, state = packet(k)
    folder = root / k
    folder.mkdir(parents=True, exist_ok=False)
    c["source"] = {
        p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()
        for p in ("simulate.py", "presets.json")
    }
    (folder / "config.json").write_text(json.dumps(c, indent=2))
    np.savez(folder / "trajectory.npz", **state)
    if k != "caustic":
        for q in range(1 + (k == "binary")):
            np.save(folder / f"emission_{q}.npy", disk(c["seed"] + q * 200))
    print(k, c["frames"], c["duration"], flush=True)

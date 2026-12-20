"""Deterministic procedural audio. Actuator speed, reaction and fracture events drive the mix."""

import numpy as np
from scipy import signal
from scipy.io import wavfile


def generate(src, output):
    case = src.name
    s = np.load(src / "state.npz")
    fs = 48000
    n = 6 * fs
    t = np.arange(n) / fs
    rng = np.random.default_rng(631)

    def env(x):
        return np.interp(30 * t, np.arange(len(x)), x)

    def norm(x):
        return x / max(np.max(abs(x)), 1e-8)

    def noise(lo, hi):
        q = signal.sosfilt(
            signal.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos"),
            rng.normal(size=n),
        )
        return q / np.std(q)

    g = s["gap"]
    speed = env(norm(abs(np.gradient(g))))
    load = env(norm(np.sqrt(s["load"])))
    phase = 2 * np.pi / fs * np.cumsum(48 + 13 * speed + 5 * load)
    x = (
        0.042 * np.sin(phase)
        + 0.023 * np.sin(phase * 2)
        + 0.009 * np.sin(phase * 5)
        + 0.013 * noise(160, 450)
        + 0.004 * noise(1900, 3500)
    ) * (0.23 + 0.77 * speed)
    x += 0.002 * noise(70, 500) + 0.012 * load * noise(80, 230)

    def hit(sec, energy, base, decay, bright):
        off = max(0, int(sec * fs))
        k = min(int(6 * decay * fs), n - off)
        if k <= 0:
            return
        q = t[:k]
        burst = np.exp(-q / decay) * (1 - np.exp(-q * 2700))
        y = sum(
            np.sin(2 * np.pi * q * f * base) * gain * np.exp(-q * i / decay)
            for i, (f, gain) in enumerate(
                [(1, 1), (1.61, 0.59), (2.47, 0.41), (3.95, 0.2)]
            )
        )
        x[off : off + k] += (
            energy * (y + bright * rng.normal(size=k) * np.exp(-q * 5 / decay)) * burst
        )

    hit(0.17, 0.12, 83, 0.086, 0.22)
    first = np.where(s["load"] > 0)[0][0]
    hit(first / 30, 0.22, 106, 0.082, 0.29)
    hit(np.argmin(g) / 30, 0.13, 79, 0.119, 0.22)
    hit((np.where(g < g.min() + 1.0e-5)[0][-1] + 1) / 30, 0.113, 86, 0.076, 0.34)
    if case == "porcelain":
        for k, a in enumerate(np.diff(s["metric"], prepend=0)):
            for _ in range(min(24, int(a))):
                hit(
                    (k + rng.uniform(-0.45, 0.65)) / 30,
                    rng.uniform(0.008, 0.038),
                    rng.uniform(1000, 3200),
                    rng.uniform(0.027, 0.16),
                    0.53,
                )
        events = norm(np.sqrt(s["impact"]))
        for k, a in enumerate(events):
            if k < first:
                continue
            if a > 0.15:
                hit(k / 30, 0.063 * a, 586 + rng.random() * 760, 0.055, 0.65)
        x += 0.025 * env(events) * noise(2400, 7600)
    elif case in ["can", "copper"]:
        fail = norm(abs(np.gradient(s["metric"])))
        x += env(fail) * (0.021 * noise(2200, 7400) + 0.036 * noise(270, 1300))
        for k, a in enumerate(fail):
            for _ in range(rng.poisson(6 * a)):
                hit(
                    (k + rng.random()) / 30,
                    0.084 * a**0.55,
                    rng.uniform(420, 1550) if case == "can" else rng.uniform(280, 920),
                    rng.uniform(0.008, 0.035),
                    0.6,
                )
    x *= np.minimum(1, t * 25) * np.minimum(1, (6 - t) * 12)
    x = np.tanh(x * 2.15)
    wavfile.write(output, fs, (x * 30000).astype("i2"))

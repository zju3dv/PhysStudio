"""Procedural pigment, venation and relief maps in material coordinates."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pathlib import Path


def generate(dest):
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4591)
    s, v = np.mgrid[0.0:1.0:1024j, -1.0:1.0:1024j].astype("f")

    def noise(sig):
        a = gaussian_filter(rng.normal(size=s.shape).astype("f"), sig)
        return a / a.std()

    soft = noise(15)
    micro = noise(0.72)
    fine = noise((26, 1.2))

    def palette(x, values):
        return np.stack(
            [np.interp(x, [q[0] for q in values], [q[j] for q in values]) for j in [1, 2, 3]], -1
        )

    for k in ["rose", "lily", "dahlia", "leaf", "bract"]:
        av = np.abs(v)
        a = (
            av
            + (0.035 * np.sin(10 * s + av * 7) + 0.012 * np.cos(17 * s - 8 * v)) * (1 - av)
            + 0.002 * soft
        )
        veins = 1 - (1 - a) * (0.72 + 0.28 * s)
        if k == "lily":
            veins = v + 0.11 * v * (1 - s) + 0.003 * soft
        if k == "rose":
            veins = v * (0.82 + 0.18 * s) + 0.046 * np.sin(6 * s + 5 * v) + 0.004 * soft
        q = veins * 29
        wav = np.cos(q * 6.283)
        cap = ((wav + 1) * 0.5) ** 10
        minor = (0.5 + 0.5 * np.cos((q * 3.83 + soft * 0.074) * 6.283)) ** 6
        rib = np.exp(-v * v * 1200)
        ridge = np.exp(-v * v * 280)
        rel = 0.45 + 0.14 * cap + 0.055 * minor + 0.17 * ridge + 0.017 * micro + 0.052 * fine
        if k == "lily":
            x = s + 0.24 * av**2 + 0.025 * soft + 0.009 * fine
            col = palette(
                x,
                [
                    (0, 166, 184, 50),
                    (0.16, 229, 195, 66),
                    (0.28, 250, 134, 114),
                    (0.48, 241, 57, 106),
                    (0.75, 255, 117, 160),
                    (0.94, 255, 213, 215),
                    (1.08, 255, 247, 228),
                ],
            )
            white = np.clip((av - 0.67) * 4.2 + 0.18 * soft + 0.08 * fine, 0, 1) ** 1.3
            col += white[..., None] * ([255, 243, 230] - col) * 0.96
            col += ridge[..., None] * ([255, 223, 188] - col) * 0.46
            for j in range(188):
                i = int(rng.uniform(165, 665))
                w = int(rng.uniform(-1, 1) * 390 * np.sin((i - 120) * 0.005))
                y = 512 + w
                if abs(w) < 22:
                    continue
                yy, xx = np.mgrid[-20:21, -20:21]
                r = rng.uniform(2, 7.5) * (1.45 - 0.001 * i)
                dot = np.exp(-(((xx / (0.71 * r)) ** 2 + (yy / (1.22 * r)) ** 2) ** 1.45))
                sl = np.s_[i - 20 : i + 21, y - 20 : y + 21]
                col[sl] += dot[..., None] * ([99, 11, 32] - col[sl]) * 0.92
                rel[sl] += 0.35 * dot
        elif k == "rose":
            x = s + 0.022 * soft + 0.007 * fine + 0.036 * av
            col = palette(
                x,
                [
                    (0, 204, 100, 42),
                    (0.38, 250, 107, 77),
                    (0.65, 238, 54, 76),
                    (0.90, 227, 36, 79),
                    (1.02, 253, 132, 130),
                    (1.15, 255, 189, 155),
                ],
            )
            rel = 0.45 + 0.10 * cap + 0.04 * minor + 0.023 * micro + 0.054 * fine + 0.021 * soft
        elif k == "dahlia":
            x = s + 0.018 * soft + 0.005 * fine + 0.032 * av
            col = palette(
                x,
                [
                    (0, 250, 148, 30),
                    (0.39, 255, 166, 37),
                    (0.58, 255, 128, 44),
                    (0.82, 247, 59, 60),
                    (0.905, 252, 92, 73),
                    (1.0, 255, 212, 158),
                    (1.1, 255, 244, 207),
                ],
            )
        else:
            side = np.abs(v)
            x = (s - 0.23 * side**1.61 - 0.052 * side + 0.004 * soft) * 11
            primary = np.exp(-(((x - np.round(x)) * 18) ** 2)) * (1 - side**3)
            secondary = np.exp(
                -((((x + 0.46 * side) * 4 - np.round((x + 0.46 * side) * 4)) * 20) ** 2)
            )
            f = (
                0.39
                + 0.058 * soft
                + 0.23 * side
                + 0.27 * primary
                + 0.06 * secondary
                + 0.52 * ridge
                + 0.45 * rib
            )
            if k == "bract":
                f = 0.42 + 0.28 * av - 0.13 * s + 0.15 * cap + 0.08 * soft + 0.22 * ridge
            col = palette(
                f,
                [
                    (0, 9, 24, 14),
                    (0.33, 13, 51, 29),
                    (0.60, 44, 79, 34),
                    (0.86, 85, 119, 46),
                    (1.5, 170, 192, 70),
                ],
            )
            rel = (
                0.4
                + 0.22 * primary
                + 0.08 * secondary
                + 0.24 * ridge
                + 0.24 * rib
                + 0.03 * micro
                + 0.04 * soft
            )
        col *= (1 + 0.022 * fine + 0.017 * micro + 0.016 * soft - 0.048 * cap + 0.017 * minor)[
            ..., None
        ]
        Image.fromarray(np.clip(col, 0, 255).astype("uint8")[::-1]).save(dest / (k + ".png"))
        Image.fromarray(np.clip(255 * rel, 0, 255).astype("uint8")[::-1]).save(
            dest / (k + "_h.png")
        )


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]))

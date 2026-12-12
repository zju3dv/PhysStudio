"""Out-of-focus studio fields, deterministic and free of source photos."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def generate(dest):
    rng = np.random.default_rng(701)
    y, x = np.mgrid[1:0:540j, 0:1:960j].astype("f")
    for k, top, bottom in [
        ("lily", [54, 87, 67], [4, 22, 25]),
        ("rose", [70, 97, 91], [16, 34, 39]),
        ("dahlia", [83, 73, 89], [13, 17, 31]),
    ]:
        q = 0.45 * y + 0.36 * (1 - x) + 0.22 * np.exp(-((x - 0.18) ** 2 + (y - 0.78) ** 2) * 10)
        rgb = np.array(bottom) + q[..., None] * (np.array(top) - bottom)
        for i in range(100):
            cx, cy = rng.uniform(-0.08, 1.08, 2)
            radius = rng.uniform(0.05, 0.52)
            r = np.hypot((x - cx) * 1.7778, y - cy) / radius
            m = np.clip(1.25 - r, 0, 1)
            m = m * m * (3 - 2 * m)
            rgb += rng.uniform(-0.16, 0.19) * m[..., None] * top
        for i in range(86):
            cx, cy = rng.uniform(-0.08, 1.08, 2)
            radius = rng.uniform(0.023, 0.12)
            r = np.hypot((x - cx) * 1.7778, y - cy) / radius
            m = np.clip((1.14 - r) * 4.2, 0, 1)
            m = m * m * (3 - 2 * m)
            rgb += rng.uniform(0.015, 0.105) * m[..., None] * np.array([97, 95, 62])
        rgb = gaussian_filter(rgb, (9, 9, 0)) * 0.78 + 6
        Image.fromarray(np.clip(rgb, 2, 254).astype("uint8")).resize(
            (1920, 1080), Image.Resampling.BICUBIC
        ).save(dest / (k + "_studio.png"))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))

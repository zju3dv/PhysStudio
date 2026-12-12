"""Seeded panoramic star field and face-on distant spiral in linear light."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image


def fractal(gen, x, y, first, decay=0.68, n=8):
    size = 512
    out = np.zeros_like(x)
    for k in range(n):
        src = gen.standard_normal((size, size), dtype=np.float32)
        out += decay**k * map_coordinates(src, [y * first, x * first], order=3, mode="grid-wrap")
        first *= 2.08
    return out


def galaxy(gen, N=1536):
    a = (np.arange(N, dtype=np.float32) + 0.5) / N - 0.5
    x, y = np.meshgrid(a, -a)
    u = 0.81 * x + 0.586 * y
    v = (0.81 * y - 0.586 * x) * 1.7
    gas = fractal(gen, u, v, 25, 0.71)
    dust = fractal(gen, u, v, 47, 0.78)
    heat = fractal(gen, u, v, 17, 0.60)
    r = np.hypot(u, v)
    phi = np.arctan2(v, u)
    phase = 2 * phi + 6.7 * np.log(0.047 + r) + 0.38 * gas
    arms = np.exp(
        1.25 * np.cos(phase) + 0.38 * np.cos(3 * phi + 11 * np.log(0.04 + r) + 0.8 * dust)
    )
    cover = np.exp(
        -np.exp(1.09 * dust + 0.4 * gas + 1.6 * np.cos(phase - 0.83) - 2.1)
        * np.minimum(r / 0.045, 1)
    )
    fall = np.clip((0.495 - r) * 12, 0, 1) ** 2
    a = (0.6 + arms) * np.exp(-8 * r + 0.64 * gas + 0.22 * heat)
    gold = np.array([1.0, 0.57, 0.27], np.float32)
    blue = np.array([0.21, 0.48, 1.0], np.float32)
    mint = np.array([0.34, 0.90, 0.98], np.float32)
    bulge = np.hypot(x, y * 1.13)
    core = 12 * np.exp(-bulge * 95) + 1.95 * np.exp(-bulge * 27)
    cluster = np.exp(0.92 * heat + 0.55 * dust) * a
    col = a[..., None] * (blue * 0.64 + mint * 0.13) + (0.09 * cluster)[..., None] * [
        1.0,
        0.54,
        0.4,
    ]
    col += core[..., None] * (gold + 0.25) + (0.32 * a * np.exp(-11 * r))[..., None] * gold
    col *= cover[..., None] ** np.array([0.76, 1.0, 1.3], np.float32)
    points = gen.pareto(1.5, r.shape).astype(np.float32)
    stars = gaussian_filter((points > 6) * np.minimum(40, points) * a, 0.78)
    col += stars[..., None] * (blue + 0.4) * 0.5
    col += gaussian_filter(col, (18, 18, 0)) * 0.14
    return (col * fall[..., None]).astype(np.float32)


def panorama(gen, h=2048):
    w = h * 2
    y, x = np.mgrid[:h, :w].astype(np.float32)
    ra = ((x + 0.5) / w - 0.5) * (np.pi * 2)
    dec = (0.5 - (y + 0.5) / h) * np.pi
    lat = dec - 0.50 * np.sin(ra + 0.18) + 0.23
    # Periodic longitude with a fading polar cap.
    u = np.sin(ra) * np.cos(dec)
    v = lat + 0.13 * np.cos(ra * 2)
    gas = fractal(gen, u, v, 4, 0.69)
    cloud = fractal(gen, u, v, 9, 0.72)
    lane = fractal(gen, u, v, 6, 0.73)
    band = np.exp(-2.8 * np.abs(lat - 0.056 * gas))
    cap = np.cos(dec) ** 2
    extinction = np.exp(-np.exp(-0.9 + 1.35 * lane + 0.39 * cloud) * np.exp(-2 * np.abs(lat)))
    veil = np.exp(0.5 * gas + 0.26 * cloud) * (0.3 + 2 * band) * extinction * cap
    rgb = np.array([0.0018, 0.0036, 0.007], np.float32) * veil[..., None]
    rgb += (np.exp(0.77 * cloud + 0.32 * gas) * cap * extinction * band)[..., None] * np.array(
        [0.006, 0.0025, 0.0014], np.float32
    )
    rgb += [0.0005, 0.00085, 0.0017]
    # Seed bright points uniformly in solid angle, biasing towards the band.
    n = 215000
    sx = gen.integers(0, w, n)
    sy = (np.arccos(gen.uniform(-1, 1, n)) * (h / np.pi)).astype(int)
    col = np.array(
        [[0.5, 0.7, 1.0], [1.0, 0.9, 0.72], [0.9, 0.97, 1.0], [1.0, 0.58, 0.28], [0.43, 0.78, 1.0]],
        np.float32,
    )
    light = np.zeros_like(rgb)
    mag = (
        np.minimum(17, 0.032 * (1 + gen.pareto(1.02, n)))
        * (0.45 + 1.9 * band[sy, sx])
        * (0.5 + 0.5 * extinction[sy, sx])
    )
    light[sy, sx] = col[gen.integers(0, len(col), n)] * mag[:, None]
    for sigma, alpha in [(0.59, 1.0), (1.75, 0.21), (5.0, 0.18)]:
        rgb += gaussian_filter(light, (sigma, sigma, 0), mode="wrap") * alpha
    return rgb


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    for name, func in [("galaxy", galaxy), ("stars", panorama)]:
        rgb = func(np.random.default_rng(722))
        np.save(root / (name + ".npy"), rgb)
        im = Image.fromarray(np.uint8(255 * (rgb / (1 + rgb)) ** 0.45))
        im.thumbnail((1200, 900))
        im.save(root / (name + ".jpg"), quality=96)
        print(name, rgb.shape, rgb.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)

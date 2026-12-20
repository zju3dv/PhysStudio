"""Paint a cobalt floral pattern on a cylindrical UV chart."""

import numpy as np
from PIL import Image, ImageDraw


def generate(output):
    w, h = 4096, 1536
    im = Image.new("RGB", (w, h), (238, 239, 222))
    d = ImageDraw.Draw(im)
    navy = (14, 47, 106)
    blue = (21, 72, 139)
    ink = (10, 35, 84)
    ivory = (243, 243, 224)
    gold = (202, 150, 68)

    def band(a, b, c):
        d.rectangle((0, int(h * a), w, int(h * b)), fill=c)

    def line(coords, c, r):
        d.line([tuple(p) for p in coords], fill=c, width=r, joint="curve")

    def circ(x, y, r, c):
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)

    for a, b in [(0, 0.185), (0.86, 1)]:
        band(a, b, navy)
    for i in range(-1, 34):
        x = i * w / 32
        for cy in [148, h - 90]:
            for r in range(12, 63, 12):
                d.arc((x - r, cy - r, x + r, cy + r), 180, 360, ivory, 5)
                d.arc(
                    (x + 64 - r, cy - 47 - r, x + 64 + r, cy - 47 + r),
                    180,
                    360,
                    ivory,
                    5,
                )
    for y in [0.025, 0.135, 0.16, 0.187, 0.216, 0.835, 0.866, 0.965, 0.986]:
        band(y, y + 0.005, gold)
    for y in [0.196, 0.826]:
        band(y, y + 0.01, ink)
    # Undulating vines, leaves and chrysanthemum rosettes.
    for phase in [0, np.pi]:
        t = np.linspace(0, w, w)
        line(np.c_[t, h * 0.53 + 211 * np.sin(2 * np.pi * t / 512 + phase)], blue, 13)
    for i in range(-1, 18):
        cx = i * 256
        cy = 803 + (-1) ** i * 204
        for j in [-1, 1]:
            for k in [-1, 1]:
                t = np.linspace(0, 1, 50)
                x = cx + k * (60 + t * 119)
                y = cy + j * (22 + 142 * t**1.7)
                r = 28 * np.sin(t * np.pi) ** 0.72
                d.polygon(
                    list(
                        map(
                            tuple,
                            np.vstack([np.c_[x + r, y - r], np.c_[x - r, y + r][::-1]]),
                        )
                    ),
                    fill=navy,
                )
                line(np.c_[x, y], ivory, 3)
        for n, r, c in [(16, 162, navy), (12, 113, blue), (8, 76, ink)]:
            for j in range(n):
                theta = 2 * np.pi * j / n + 0.32
                t = np.linspace(0, 2 * np.pi, 48)
                a = r * (0.53 - 0.47 * np.cos(t))
                b = r * 0.117 * np.sin(t)
                pts = np.c_[
                    cx + np.cos(theta) * a + np.sin(theta) * b,
                    cy + np.sin(theta) * a - np.cos(theta) * b,
                ]
                d.polygon(list(map(tuple, pts)), fill=c)
                line(pts, ivory, 4)
        circ(cx, cy, 32, gold)
        circ(cx, cy, 21, ivory)
        circ(cx, cy, 14, navy)
    for i in range(32):
        x = i * 128 + 64
        for y in [408, 1212]:
            circ(x, y, 21, blue)
            circ(x, y, 12, ivory)
            circ(x, y, 6, gold)
    im.save(output)

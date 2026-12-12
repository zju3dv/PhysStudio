"""Open palm. Positions and distances in s-grid units, with y up and +z radial."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter


def field(x, y, z):
    # Asymmetric cupping across the metacarpals. The index and little
    # fingers rise slightly above the two central rays at rest.
    def blend(a, b, k):
        return np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0.0) ** 2 * (0.25 / k)

    def oval(c, s):
        return (
            np.sqrt(((x - c[0]) / s[0]) ** 2 + ((y - c[1]) / s[1]) ** 2 + ((z - c[2]) / s[2]) ** 2) - 1.0
        ) * min(s)

    def bone(a, b, vertical=1.0, width=1.0):
        # Tapered phalanges and elliptical soft tissue. Each control point
        # carries a local radius so the profile can thicken over joints.
        u, v, w = x - a[0], (y - a[1]) / vertical, (z - a[2]) / width
        i, j, k = b[0] - a[0], (b[1] - a[1]) / vertical, (b[2] - a[2]) / width
        t = np.clip((u * i + v * j + w * k) / (i * i + j * j + k * k), 0.0, 1.0)
        return (
            np.sqrt((u - i * t) ** 2 + (v - j * t) ** 2 + (w - k * t) ** 2) - a[3] - (b[3] - a[3]) * t
        ) * min(vertical, width, 1.0)

    def chain(points, vertical=1.0, width=1.0, smooth=0.17):
        h = bone(points[0], points[1], vertical, width)
        for a, b in zip(points[1:], points[2:]):
            h = blend(h, bone(a, b, vertical, width), smooth)
        return h

    # The wrist narrows gradually from an oblique cut through the forearm.
    forearm = chain(
        [
            (-13.2, 7.98, -1.8, 3.46),
            (-10.0, 6.64, -0.88, 2.90),
            (-7.4, 5.71, -0.4, 2.59),
            (-5.1, 5.31, -0.11, 2.76),
        ],
        0.71,
        1.04,
        0.44,
    )
    forearm = -blend(-forearm, x + 12.17 - 0.39 * (y - 7.47) + 0.17 * (z + 1.44), 0.32)
    # Arch of the palm, thenar and hypothenar pads.
    hand = blend(forearm, oval((-2.49, 5.01, -0.17), (6.54, 1.50, 4.16)), 1.04)
    hand = blend(hand, oval((-3.88, 5.71, 2.17), (3.54, 1.47, 2.12)), 0.74)
    hand = blend(hand, bone((-5.33, 5.59, -2.38, 1.18), (-0.31, 5.28, -3.06, 1.16), 1.18, 1.0), 0.66)
    hand = blend(hand, oval((0.87, 5.07, 0.03), (2.66, 1.23, 4.20)), 0.7)
    # MCP, PIP and DIP centers follow individual rays and have independent
    # elevation, splay and pad thickness.
    fingers = [
        ((1.82, 5.40, 3.07), (5.90, 4.97, 3.43), (8.15, 5.18, 3.51), (9.99, 5.73, 3.44), 0.98),
        ((2.20, 5.22, 1.03), (6.57, 4.91, 1.04), (9.01, 5.28, 0.99), (10.96, 6.13, 0.86), 1.01),
        ((1.88, 5.18, -1.06), (5.96, 5.05, -1.38), (8.24, 5.58, -1.63), (10.09, 6.39, -1.86), 0.935),
        ((1.22, 5.43, -2.94), (4.58, 5.52, -3.63), (6.30, 5.89, -4.05), (7.91, 6.42, -4.26), 0.813),
    ]
    for m, p, d, t, r in fingers:

        def along(a, b, u, radius, lift=0.0):
            return (
                *[a[i] * (1 - u) + b[i] * u + (lift if i == 1 else 0.0) for i in range(3)],
                radius * r,
            )

        points = [
            (*m, 1.101 * r),
            along(m, p, 0.58, 0.93),
            (*p, 0.942 * r),
            along(p, d, 0.56, 0.835, 0.04),
            (*d, 0.796 * r),
            along(d, t, 0.63, 0.805, 0.082),
            (*t, 0.685 * r),
        ]
        finger = chain(points, 1.045, 1.0, 0.108)
        pad = oval((m[0] - 0.52, m[1] + 0.16, m[2] * 0.94), (1.82, 1.048 * r, 1.168 * r))
        finger = blend(finger, pad, 0.3)
        hand = blend(hand, finger, 0.085 + 0.82 * np.clip((4.22 - x) / 2.15, 0.0, 1.0))
    # Mobile first metacarpal, proximal and distal thumb phalanges.
    # The distal pad turns back toward the palm, with a narrow flexion joint.
    thumb = chain(
        [
            (-5.44, 5.89, 2.81, 1.315),
            (-4.61, 6.64, 3.95, 1.21),
            (-3.55, 7.53, 5.19, 1.16),
            (-2.31, 8.55, 5.97, 0.967),
            (-1.52, 9.23, 6.25, 0.956),
            (-0.42, 10.01, 6.22, 0.904),
            (0.65, 10.54, 5.82, 0.75),
        ],
        1.06,
        1.0,
        0.176,
    )
    web = bone((-3.18, 6.03, 3.69, 1.24), (-1.56, 5.74, 3.8, 0.49), 0.89, 0.96)
    hand = blend(hand, web, 0.58)
    return blend(hand, thumb, 0.67)


@lru_cache(maxsize=1)
def hand_volume():
    axes = [np.arange(a, b + 0.01, 0.25, dtype="f") for a, b in ((-20, 20), (-8, 18), (-16, 16))]
    phi = field(*np.ix_(*axes))
    phi = gaussian_filter(phi, 0.48)
    normal = np.stack(np.gradient(phi, 0.25), axis=-1)
    normal /= np.maximum(1.0e-7, np.linalg.norm(normal, axis=-1, keepdims=True))
    return np.ascontiguousarray(
        np.concatenate((normal, phi[..., None]), axis=-1).reshape(-1, 4), dtype="f"
    )


@lru_cache(maxsize=1)
def mesh():
    import mcubes

    phi = hand_volume().reshape(161, 105, 129, 4)[..., 3]
    # Tricubic resampling of the same level set used for collision.
    axes = [np.arange(a, b + 0.1, 0.5, dtype="f") for a, b in ((20, 132), (36, 84), (36, 100))]
    q = np.stack(np.meshgrid(*axes, indexing="ij"))
    fine = map_coordinates(phi, q, order=3)
    v, idx = mcubes.marching_cubes(fine, 0.0)
    n = np.stack([map_coordinates(a, v.T, order=1) for a in np.gradient(fine)], axis=1)
    n /= np.maximum(1.0e-8, np.linalg.norm(n, axis=1, keepdims=True))
    verts = (v * 0.125 + [-15.0, 1.0, -7.0]).astype("f")
    return np.ascontiguousarray(verts[idx]), np.ascontiguousarray(n[idx], dtype="f")

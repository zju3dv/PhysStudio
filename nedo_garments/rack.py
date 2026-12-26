"""A stationary folding rail and four visible clamp indicators for the prescribed handles."""

import math
from mathutils import Vector
from studio import rod, box, shader
from garments import BAR, hand, smooth, FREE_WAIST, FREE_CUFF


def rack(wood, brass, pecan):
    dark = shader("Recessed fasteners", (0.046, 0.038, 0.024), 0.28, 0.65)
    for side in (-1, 1):
        x = side * 0.291
        # The near sides of the legs stay outboard of both fabric edges.
        box((x, 0, 0.322), (0.036, 0.047, 0.784), pecan, 0.016)
        box((x, 0, -0.064), (0.046, 0.423, 0.044), pecan, 0.018)
        for y in (-0.168, 0.168):
            box((x, y, -0.091), (0.037, 0.071, 0.014), dark, 0.006)
        for i, r in enumerate([0.028, 0.022, 0.013]):
            a = side * (0.268 + i * 0.02)
            rod(
                (a, 0, BAR),
                (a + side * 0.022, 0, BAR),
                r,
                brass if i != 1 else pecan,
                0.002,
            )
        rod((side * 0.329, 0, BAR), (side * 0.332, 0, BAR), 0.006, dark)
        for h in (-0.037, -0.028, 0.6):
            box((x, 0, h), (0.0375, 0.048, 0.004), brass, 0.0018)
    box((0, 0, -0.041), (0.556, 0.034, 0.038), wood, 0.009)
    box((0, -0.075, -0.119), (2.1, 1.44, 0.042), wood, 0.011)


def build_clips(tags, first, brass):
    shell = shader("Black anodized aluminium", (0.031, 0.044, 0.052), 0.29, 0.55)
    pad = shader("Grip liner", (0.008, 0.011, 0.013), 0.75)
    wire = shader("Braided cable", (0.13, 0.10, 0.075), 0.54, 0.5)
    result = []
    for row in (0, 82):
        sign = 1 if row == 82 else -1
        for side in (-1, 1):
            i, j, _ = tags.T
            mid = first[(j == row) & (i * side >= 8) & (i * side <= 11), 0].mean()
            parts = []
            for k in (-1, 1):
                parts.append(
                    (
                        box((0, 0, 0), (0.052, 0.027, 0.006), shell, 0.002),
                        k,
                        0.000,
                        0.0087,
                    )
                )
                parts.append(
                    (
                        box((0, 0, 0), (0.048, 0.015, 0.0028), pad, 0.0009),
                        k,
                        0.003,
                        0.0045,
                    )
                )
            parts.append(
                (box((0, 0, 0), (0.046, 0.015, 0.024), shell, 0.003), 0, -0.017, 0)
            )
            parts.append(
                (box((0, 0, 0), (0.035, 0.003, 0.017), brass, 0.001), 0, -0.024, 0)
            )
            cable = rod((0, 0, 0), (0, 0, 2.0), 0.0013, wire, 0.0001)
            result.append((row, sign, float(mid), parts, cable))

    def pose(frame):
        for row, sign, mid, parts, cable in result:
            release = FREE_WAIST if row == 82 else FREE_CUFF
            y, z, a = hand(row, min(frame, release) / 24.0)
            q = frame - release
            gap = 0.011 * smooth(q, 0, 4)
            retreat = smooth(q, 1, 14)
            lift = smooth(q, 8, 38)
            a *= 1 - smooth(q, 7, 26)
            center = Vector(
                (
                    mid,
                    -z - sign * (0.118 * retreat + 0.11 * lift),
                    y - 0.023 * smooth(q, 1, 6) + 1.35 * lift,
                )
            )
            tangent = sign * Vector((0, math.cos(a), math.sin(a)))
            normal = Vector((0, -math.sin(a), math.cos(a)))
            for obj, k, v, h in parts:
                obj.location = center + v * tangent + k * (h + gap) * normal
                obj.rotation_euler = (a, 0, 0)
            cable.location = center - 0.018 * tangent + Vector((0, 0, 1.0))

    return pose

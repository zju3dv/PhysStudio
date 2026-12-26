"""Gentle vertical follow with fixed viewing direction and no orbit."""

from garments import smooth


def optics(frame):
    u = smooth(frame, 14, 122)
    v = smooth(frame, 57, 165)
    return (0.735 - 0.289 * u, 1.24 - 0.32 * v, (1.68, -1.88, 0.83))

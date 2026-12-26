# Pillow checks

Run `python nedo_pillow/check_take.py` with NumPy to check all patterns and
handle paths without NeDO. Supply a simulation directory as its argument to
inspect saved frames. The [launcher](README.md) runs this check before rendering.

| Reference sequence | Vertices | Triangles | Lowest triangle clearance bound (mm) | Peak edge length ratio |
| --- | ---: | ---: | ---: | ---: |
| sleeve | 4,841 | 9,600 | 1.600 | 1.2484 |
| cushion | 4,657 | 9,216 | 2.542 | 1.2125 |
| bolster | 4,351 | 8,640 | 0.754 | 1.1929 |

Each reference sequence has 192 saved frames and ends at solver step 2,436.
The audit checks timestamps, opening topology, handle selection, release
schedule, trace lengths and finite coordinates. It samples vertices, edge
midpoints and face centroids against the analytic core. A supporting plane of
the convex core gives a lower bound for each triangle. A nonpositive bound
requires inspection. All three reference sequences had positive bounds and
zero reported vertex penetration.

These are measured values from saved simulations. They are not error
tolerances. The audit does not certify cloth self-contact, intermediate
substeps or the thickened render surface. A shorter run has status `smoke`.

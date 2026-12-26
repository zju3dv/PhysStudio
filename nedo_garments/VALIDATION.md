# Garment checks

The [launcher](README.md) runs `verify.py` in background Blender. It rebuilds
each pattern and collider, checks the pin mask and rigid motion at each saved
frame, and compares solver time against video time. The first recorded step
is zero for the shirts and 546 for the trousers. Each subsequent frame adds
13 steps. The rail remains fixed through both releases.

| Reference sequence | Vertices | Triangles | Final step | Minimum vertex gap (mm) | Peak edge length ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| fold | 5,122 | 10,080 | 2,483 | 3.217 | 1.1940 |
| hanger | 5,122 | 10,080 | 2,483 | 3.675 | 1.0918 |
| trousers | 5,425 | 10,720 | 3,029 | 3.450 | 1.1422 |

The Blender bounding volume hierarchy test found zero cloth–body intersections
and zero nonadjacent cloth triangle intersections in the 192 saved frames of
each reference sequence. It excludes triangle pairs sharing a vertex. The
minimum vertex gap measures signed distance to a collision surface. A gap
below the nominal contact radius is compatible with contact.

For the trousers, the first recorded proximity contact was frame 31. Inspect
frames 102–103 and 133–134 to see the release order. A short run shows only
the prefix of this motion. The checks exclude intermediate substeps and
the subdivided render surface. The reported measurements depend on hardware
and solver versions.

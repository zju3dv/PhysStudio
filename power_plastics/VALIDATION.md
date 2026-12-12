# Power Plastics validation

## Reproduce the checks

Use the [run guide](README.md) for installation. From the PhysStudio root
with a fresh directory for each shot, run

```bash
python -m power_plastics.simulation.checks --gpu 0
python -m power_plastics.surface.geometry_checks
for scene in letters flush palm; do
  python -m physstudio run power_plastics "$scene" --gpu 0 \
    --frames 3 --width 320 --output "outputs/check_foam/$scene"
done
```

## Numerical checks

The isolated 48-site checks compare sparse transport against dense sums,
verify tile independence, inspect air and floor capacity, and compare two
GPU sweeps with a serial NumPy update in the same order. The maximum
relative row error was below 1.2 × 10⁻⁷, maximum absolute column error
below 3.1 × 10⁻⁵ of a full cell, and maximum grid velocity difference below
9 × 10⁻⁵ in simulation units. The independent geometric checks cover a
single bubble, a bisector, translation, wall clipping, a random pack and
a lattice. They recover signed volumes from the saved facets, check closure
and compare the power distance across shared faces.

## Public pipeline

All three presets completed three-frame runs on an RTX 3090 with the
production spatial resolution and substeps. Each produced and decoded a
320 × 180 H.264 clip. The five initial arrays matched the full runs exactly.
At the third recorded sample, RMS position differences in grid units were
8.53 × 10⁻⁶ or less for letters, 0.00102 or less for the bowl and
1.93 × 10⁻⁶ or less for the hand. GPU reductions and tile ordering can
produce small differences. Resuming each two-frame recording to three
retained the saved prefix. A render resume kept all existing image hashes
and rejected a change of width. A separate take rendered in two ranges
and encoded successfully.

We also reconstructed and rendered one frozen production state per scene.
At zero-based frames 140, 57 and 96 the bubble triangle arrays, liquid
geometry where applicable, and 1920 × 1080 PNGs before grading matched
the production files exactly. The three gallery clips are the original
720p review encodes. Full-length statistics below use the 144 recorded
states per scene from the production runs.

## Recorded trajectories

| Measurement | Letters | Bowl | Palm |
| --- | ---: | ---: | ---: |
| Solver substeps | 1,584 | 1,728 | 288 |
| Maximum pre-normalization transport row error | 0.4925% | 0.6572% | 0.4888% |
| Peak relative bubble volume error on disk | 0.00986% | 0.000574% | 0.00961% |

The final letter stack touches the floor and all six walls. During mesh
export, eight triangles collapsed to zero area at float32 precision and
were removed before verification. The last hand sample has 2,944 centers
above y = 6 and 1,181 below y = 3 in grid units.

In the bowl, 23,027 of the 23,167 foam centers reached the exterior below
the rim by the last sample. All 144 water meshes were closed, consistently
oriented and free of zero-area triangles. The maximum relative liquid
volume error was below 0.05%. The jet core remained filled between heights
8.2 cm and 12.55 cm with a conservative minimum radius of 1.294 cm.

The bowl retains isolated close particle pairs in 134 samples, up to 40
pairs with separation below 10% of the sum of their equivalent radii.
Some smooth water normals oppose a face locally, so ray entry and exit
use geometric winding. Contact checks concern centers. Exported films
can locally intersect the curved bowl or fingers. These checks measure
numerical consistency. No measured reference velocity field is available.

# Smoke Splats validation

## Public entry point

Each preset ran through `python -m physstudio run smoke_splats` with
`--frames 4 --width 320` on an RTX 3090. These runs use the full grid
and particle schedules through state 15. They exercise simulation, saving
and loading positions, Gaussian rendering and H.264 encoding at 320 × 360.
Suzanne also exercises procedural mesh export with Blender 4.2.9 LTS.

## Gallery recordings

The following measurements come from the original 228-state recordings.
Each gallery movie starts at state 12 and contains 216 frames.

| Scene | Peak component CFL | Peak RMS divergence | Last particle count | Centers inside solid |
| --- | ---: | ---: | ---: | ---: |
| Suzanne | 0.378 | 2.64e−7 | 2,162,532 | 0 |
| Sphere | 0.437 | 4.83e−7 | 2,400,840 | 0 |
| Biplume | 0.506 | 3.34e−7 | 4,020,552 | — |

The Courant numbers and divergence are maxima over recorded states.
Independent checks recomputed kinetic energy and divergence from saved
face velocities. The two obstacle runs also had zero velocity on blocked
faces. Center distances were measured against the analytic sphere and
the posed triangles. The minimum clearances were 0.205 and 0.174 grid
cells respectively. The tests concern particle centers. A finite optical
footprint can still overlap the surface.

## Optional checks

From the repository root, run the projection, transport and optical tests
with a CUDA device visible. The last two commands use Blender and the
generated Suzanne mesh.

```bash
python -m smoke_splats.checks outputs/smoke_checks
python -m smoke_splats.check_optics outputs/smoke_checks
python -m smoke_splats.assets
python -m smoke_splats.check_boundary "${PHYSSTUDIO_DATA_ROOT:-data}/smoke_splats/suzanne/suzanne.npz" outputs/smoke_checks/boundaries
```

After running the default Sphere and Suzanne commands, check opaque depth
and shadows with the recorded scene geometry.

```bash
python -m smoke_splats.check_studio outputs/smoke_checks/lighting.json \
  outputs/smoke_splats/sphere/replay/sphere \
  outputs/smoke_splats/suzanne/replay/suzanne
```

The [harness](README.md) also supports `--stage verify` for an individual
recording. GPU reductions can vary slightly across runs.

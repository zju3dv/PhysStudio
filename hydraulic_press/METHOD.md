# Model and outputs

The ram follows a prescribed gap in decimetres. Contact drives the specimen.
Each preset includes the approach, hold and release. The boundary schedule
does not model the hydraulic circuit. The can is an empty shell with no
internal fluid or pressure. Its dimensions are illustrative.

## Plastic shells

The can has 68 nodes around each of 51 rings. A small initial imperfection
seeds buckling. The rims remain round and parallel to the dies. The copper
core has 267 nodes across each of 17 depth layers, with diagonal connections
between neighboring layers. All nodes move in three dimensions.

Warp CUDA graphs integrate the shell networks. Each substep predicts positions,
projects edge lengths and three-node bending angles with graph-colored XPBD
passes, resolves contact, updates plastic rest angles beyond a yield interval
and recovers velocities. Rest angles carry deformation across substeps.
The can uses 12 substeps and 52 outer passes per video frame. Copper uses
14 and 18. A hash grid supplies at most 32 neighbors per vertex for discrete
sphere contact. This approximation can miss edge and face crossings.
The rendering mesh adds thickness and smooths sharp features.

## Porcelain

A seeded periodic Voronoi chart defines 180 rigid pieces and 503 breakable
interfaces. PyBullet advances convex bodies and evaluates joint wrenches
at 1080 Hz. Warp compares weighted force and moment against a per-link
threshold. Failed links are removed permanently. After damage, Warp limits
vertical overlap of the visible polyhedra with the tools. The corrected poses
feed the next rigid step. Playback slows near fracture. The six-second film
covers 1.492 seconds of physical time.

## Records

- `state.npz` contains positions (`p`) or fragment translations and xyzw quaternions
  (`pose`), the gap, reaction and material metric. Porcelain also records
  `physical_time`, interface pairs and their failure steps.
- `history.csv` records display time in seconds, gap in decimetres, reaction
  and metric. Shell metrics are mean absolute plastic rest-angle changes in
  radians. The porcelain metric counts failed links.
- `config.json` stores the scene settings. `audit.json` reports geometric and
  contact checks. Frame numbers start at zero.
- The shell reaction accumulates upper-die position corrections divided by
  squared substep duration and averaged over substeps. The vase uses Bullet
  normal reactions. Model scale, masses and numerical iterations affect both
  values. Do not infer physical press loads or compare forces between models.

See [sources](references/sources.json) for the visual reference, XPBD method
and runtime dependencies. The generated scenes and recorded motions are original.

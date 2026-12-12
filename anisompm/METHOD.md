# Anisotropic fracture

[Wolper et al.](https://doi.org/10.1145/3386569.3392428) describe a material point method for solids with preferred fracture directions. The [reference scenes](https://github.com/penn-graphics-research/ziran2020/tree/5c52c26936b30d445e668cd7ef700bcbf9e6ff7e/Projects/anisofracture/examples) supply dimensions, elasticity, toughness and grip motion. This implementation uses the explicit history formulation in Warp.

## Material and damage

The columns of the initial deformation gradient store an orthonormal material frame. With damage `d` and residual stiffness `r`, the matrix degradation is `g = r + (1 - r)(1 - d)^2`. Pork and beef use the stable Neo-Hookean matrix with an additional stretch energy along each reinforced direction. The fiber contribution and compressive volume penalty retain their stiffness. Citrus uses an upper triangular QR strain model. The radial stretch term in the pulp stays intact.

[model.py](model.py) projects the undegraded matrix Cauchy stress onto its tensile spectrum and rotates it into the material frame. With this stress `S` and `A = diag(1 + alpha1, 1 + alpha2, 1)`, the driving ratio is `phi = tr(A S A S) / sigma_c^2`. We calibrate the threshold from a uniform stretch without the extra fiber stiffness. The rind has damage disabled.

[mpm.py](mpm.py) transfers damage to the grid with normalized cubic B-splines. Their second derivatives provide the Laplacian. The length scale is half a grid cell. The explicit update uses the maximum stored drive and clips negative increments to zero.

```text
H = max(H, zeta * max(phi - 1, 0))
d = min(1, d + dt / eta * max((1 - d) * H - d + l0^2 * laplacian(d), 0))
```

Mechanics uses quadratic particle-in-cell transfers and symplectic Euler. The grid receives mass, momentum and the internal stress impulse. Gravity, board contact and moving grip regions act on grid velocities before the particle update. The utensils follow these prescribed regions. The simulation does not solve rigid utensil dynamics or the paper's implicit optimization problem.

## Scenes and time

| Scene | Preferred directions | Substeps per sample | Sample rate | Full saved range |
| --- | --- | ---: | ---: | --- |
| Dongpo Pork | Two horizontal axes, x and z | 167 | 24 Hz | 144–352 |
| Beef | Normalized (0.9487, 0, -0.3156) | 42 | 48 Hz | 0–144 |
| Orange Slice | Radial pulp, elastic rind | 58 | 48 Hz | 0–160 |

[Presets](presets.py) define the constants and [shot settings](presets.json) define the cuts and sampling intervals. All runs start at rest. Pork settles for six seconds before recording. Beef and orange play at half speed. The last two recordings extend past the film cuts to retain the full fracture history. A shorter run can produce different surface subdivisions because it observes fewer edge failures.

The pork and beef meshes come from the authors' [data archive](references/assets.json). The archive omits the orange tetrahedra. [citrus.py](citrus.py) generates 50,000 pulp and 30,000 rind sites with a fixed seed. For these sites we move one stationary grip to (0.11, 0, -0.14) and cap the timestep at 0.00036 s.

## From particles to film

[surface.py](surface.py) and [topology.cpp](topology.cpp) reconstruct a barycentric dual surface following [Wang et al.](https://doi.org/10.1145/3340259). The first failure of each edge persists. The stretch threshold is 2.15 for damaged edges and 3.4 otherwise, with a damage gate of 0.1. The mesh separates adjacent cells along failed edges, extrapolates the new faces using local rotations and smooths the exposed surface. These operations leave the recorded trajectories unchanged.

The renderer uses rest coordinates for procedural material detail. In Orange Slice, [vesicles.py](vesicles.py) adds relief to the cut face. [membranes.py](membranes.py) attaches fine strands to separating edge pairs. They thin with peak stretch and apply no forces. The studio, utensils, cameras and lighting are built in Blender for each take.

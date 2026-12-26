# Elastic Fitting models

The arrays in `state.npz` store `xyz[frame, sector, row, component]` in millimetres, the rest geometry, section axes, contact profile, section radius, actuator samples, contact corrections and mean axial positions of the stationary control.

## Mechanics

All dynamics run on CUDA. An implicit-velocity Verlet predictor retains 83 percent of the preceding displacement each substep. A captured graph runs nine projection sweeps per substep, 24 substeps per image. A second replica advances alongside the driven system with the tool held at its initial position. The first image includes a stationary settling interval. Subsequent images follow the substep clock within one substep of nominal frame time.

The positions are three-dimensional. Material sectors stay in their local radial and axial planes. Neighbor distance projections transmit membrane tension around the closed hoop. Rest-vector penalties resist changes in section orientation. Second-neighbor links resist meridional bending. Longer perimeter links or diametral links supplement the hoop stiffness. Each color has disjoint endpoints. The rigid counterface is a piecewise linear section swept around a rounded rectangle or revolved about the spindle. For each node the nearest segment or endpoint supplies a signed gap and normal. Normal correction enforces clearance for the section radius. Tangential displacement correction is limited by the friction coefficient times the normal correction. The O-ring pusher has a finite inner edge. Only the tool position and inclination are prescribed.

| Scene | Contact and control | Camera inspection |
| --- | --- | --- |
| casefit | 216 sectors × 14 samples. The tilted vacuum fixture drives the reinforced back edge, leaving the wall and inward return free. The two ends seat at different times. Friction 0.085. | 0, 57, 73, 96, 107, 143. Check the island opening and the lower lip at the near corners. |
| earbud | 96 sectors × 22 samples. A crown press pushes a hollow flared tip over a bead. The lower aperture opens and recovers under hoop tension. Friction 0.145. | 0, 50, 69, 79, 91, 143. Look at the moving bore and the mesh viewed through the seated tip. |
| oring | 96 centerline nodes. A sleeve pushes a 3.5 mm section over the cone and cylindrical land. Hoop tension draws it into the relief as the upper shoulder clears. Friction 0.13. | 0, 45, 73, 82, 84, 87, 143. Inspect the lead-in, snap and withdrawal. |

To study tooling, edit only the boundary program in `actuator`. Its three values are height, slope along x and sleeve inner radius. The section geometry and clearance are in `model`. Effective elastic weights are in `graph_edges`, and the three friction coefficients are in `main`. Rerun the solve after changes. Rigid decorative geometry in the renderer must be kept in register if dimensions change.

## Measurements and limits

The hoop trace is the percentage change in the sum of three-dimensional edge lengths on the return lip, the leading aperture or the seal centerline relative to rest. The reported height is the mean z of the same contour. Lip reach is inward centerline offset from the phone side. The two diameters subtract the section radius from mean radial distance before doubling. The contact total in the cache sums positional corrections and has no force calibration.

`verify.py` uses the metrics and the adjacent solver source only. It checks the hash, backend, sample count, finite traces, contact, travel against stationary-tool drift, strain peak and recovery, end dimensions and late settling. The bounds apply to the supplied fixtures. The test cannot certify a rendered mesh or detect every local intersection.

These are guided, damped position-based models of aligned assembly. Circumferential slip, cross-section crushing of the seal, incompressibility, self-contact, gravity and material-specific stress calibration are omitted. The phone backing is rigid and its root follows the fixture. The earbud fork is represented mechanically by a common pressure plane. Small cosmetic features are excluded from contact. Shell thickness, rounded edges and subdivision are reconstructed from the archived center surfaces. The lighting and depth of field use scene-specific scales to keep the three subjects in comparable camera space.

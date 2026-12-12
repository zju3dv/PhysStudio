# Model and rendering

The implementation follows [Power Plastics](https://doi.org/10.1145/3618344),
Sections 3–6, with the transfer construction from
[Power PIC](https://www.math.ucla.edu/multiples/publication/qu2022powerpic.pdf).
The [presets](simulation/presets.json) give the exact parameters, release
schedules and seeds. Geometric and material choices target the motions in
the [authors’ film](https://www.youtube.com/watch?v=dWvYgMeRQ68).

## Simulation

The Warp solver uses the simulation grid spacing, time step and foam density
of 77 kg/m³ as units. At each substep it computes a sparse entropic transport
plan from material sites to a finer grid with an available volume per cell.
For equivalent radius R, the kernel variance parameter in transport cells
is 2(R/Rmin)². Samples extend to three square roots of this parameter.
The air fraction uses the minimum of the capped distance ramps
min(1, d/(2R)) raised to the scene exponent. Air takes slack in each column.
Sinkhorn scaling factors persist between steps. The saved residual measures
the relative row error before the final particle volume normalization.
At finite iteration count the column constraints can retain a residual.

The plan is integrated into linear hats on the simulation grid. The
centroid, inverse covariance and affine velocity define the Power APIC
transfer. Ten colored XPBD sweeps update velocities and project contact.
The foam uses a compressible elastic energy with a backward Euler
Herschel–Bulkley return in deviatoric Hencky strain. Liquid uses a quadratic
volumetric energy with a 300 kPa coefficient. Foam and liquid exchange
momentum through the same grid. There is no explicit surface tension,
bubble rupture or coalescence term.

| Preset | Grid | Time step | Substeps per sample | Grid ratio | E | Yield stress | Viscosity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| letters | 5 mm | 1 ms | 11 | 6 | 100 kPa | 12 Pa | 8 Pa·s |
| flush | 10 mm | 2 ms | 12 | 8 | 100 kPa | 63.8 Pa | 27 Pa·s |
| palm | 10 mm | 1 ms | 2 | 5 | 8.2 kPa | 20 Pa | 7.9 Pa·s |

The grid ratio is the simulation spacing divided by the transport spacing.
Table 1 in the paper gives ratios of 2, 2 and 4. We use finer transport
grids to resolve small sites. The air exponents are 8, 8 and 7. The
following choices are specific to the showcased simulations.

- **Letters.** Eight SIGGRAPH glyphs start with staggered activation
  times, different bubble sizes and prescribed initial velocities. The
  hexagonal glass has apothem 12 and rim height 13 in grid units. We
  lowered the yield stress and viscosity from 63.8 Pa and 54 Pa·s so the
  letters slump and fill the vessel within the shot.
- **Bowl.** A 0.530 m/s source supplies 169 water sites every three steps.
  Gravity sets the speed and cross section along the initial free jet.
  We simulate 187,948 final sites compared with about 300,000 in the paper.
  To suppress fourfold waves from Cartesian sampling, each substep uses
  a grid basis rotated about Y by the golden angle times the step index
  modulo π/2. Positions and velocities transform by Q, and the affine and
  elastic matrices by QAQᵀ. The inverse transform returns the result to
  world space. This relies on the circular bowl and vertical gravity.
  It changes numerical dissipation without adding a rotational force.
- **Palm.** A tilted cuboid with softened edges and relaxed sites folds
  over a procedural palm. Contact and rendering use the same signed
  distance field. The modulus is lower than the 100 kPa in the paper,
  and the viscosity and yield stress are tuned for a pronounced fold.

## Surface reconstruction

The [power diagram](https://www.geometry.caltech.edu/pubs/dGWH%2B15.pdf)
is reconstructed from each saved state. We generate candidate air sites
in 48 Fibonacci directions at 1.4 times the equivalent radius. Air sites
have zero weight. Newton steps solve for the other weights to match
V₀J for each bubble. The Jacobian has off-diagonal magnitudes Aᵢⱼ/(2dᵢⱼ)
for shared area A and site separation d. A preconditioned conjugate
gradient solve and backtracking keep the cells nonempty. Shared triangles
appear once. The finite tank clips the glass walls below its rim only.

For the bowl, an anisotropic density estimate follows the local liquid
distribution. We extract a volume-matched isosurface on a 0.115 cm grid
with kernel spacing 0.385 cm. The geometry is independent of the
transport kernel. The surface export checks triangle winding, edge
pairing, volume, normals and occupancy along the jet axis.

## Optics

The [shot settings](rendering/shots.json) describe three studio light
setups, exposures, aperture sampling budgets and fixed RGB response curves.
The OptiX tracer uses planar shared facets, smooth exterior normals, a
two-interface incoherent Fresnel film response, glass and water refraction
and a thin lens. A short reflection walk and depth-dependent indirect light
approximate multiple scattering. Floor shadows are analytic. The model
omits spectral interference. The letter shot estimates two motion keys per
vertex from the four nearest site velocities. A shutter of 0.048 frame keeps
the fast releases readable. Other scenes use one pose per frame.

The camera follows a smooth path over the original 144 samples. Encoding
applies a fixed curve in 16-bit RGB, then converts to BT.709 YUV420p for
H.264. All three clips use the simulated states directly.

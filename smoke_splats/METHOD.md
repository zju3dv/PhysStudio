# Forward smoke simulation

[LagrangianSplats](https://taoningxiao.github.io/lagrangiansplats/) estimates
fluid motion and appearance from camera observations. These scenes use the
center transport equation from that work. A forward momentum solver supplies
the velocities. Sources, lighting and camera paths come from
[presets.json](presets.json). The [source list](references/sources.json)
links the paper, implementation and visual references.

## Flow and transport

The domain measures 2 × 2.5 × 2 in model units with Y up and periodic outer
boundaries. On a staggered 160 × 200 × 160 grid, Warp advances momentum
with centered fluxes, viscosity and a fourth-difference filter. Each stage
of the third-order Runge–Kutta update uses a PyTorch FFT to solve the
pressure equation. The Fourier symbol matches the discrete divergence
and gradient, with the zero-frequency pressure set to zero.

Gaussian centers follow the flow using Heun integration. Each face velocity
component uses a quadratic B-spline along the face normal and linear hats in
the other directions. The derivative of the quadratic basis gives a difference
of two shifted linear bases. This makes the divergence of the interpolated
field agree with the interpolated discrete divergence inside the stencil.
See [divergence-free interpolation](https://www.cs.ucr.edu/~craigs/papers/2021-div-free/paper.pdf).

| Preset | Step | Steps per state | Emission |
| --- | ---: | ---: | --- |
| Suzanne | 0.003 | 4 | 2,162,532 parcels in one initial puff |
| Sphere | 0.003 | 5 | 2,106 parcels per step |
| Biplume | 0.004 | 3 | 2,939 pairs per step after 465 clear-air steps |

Biplume relaxes air toward two slightly offset nozzle profiles. Weak swirl,
pulsation and a lobed lip break symmetry. Scrambled Sobol samples seed
independent particles at the two sources. The tracers are passive.

In Sphere and Suzanne, parcels deposit heat on the grid using trilinear
weights. The heat decays with age. At each vertical face, the mean adjacent
concentration `c` produces an upward acceleration `heat * c / (1 + mix * c)`.
The Sphere inlet stays on. Suzanne's initial impulse ends at time 0.165.
The buoyancy model omits combustion and heat conduction through solids.

## Obstacles

Let P denote the periodic projection and S the scatter of impulses onto
fluid–solid faces. The constrained projection is
`P - P S (Sᵀ P S)⁺ Sᵀ P`. A dense factorization built once in double
precision handles the static boundary. Each stage uses two periodic
projections, a single-precision matrix-vector product and a face mask.
Memory grows quadratically with the number of constrained faces.
The voxel boundary enforces zero normal flow without resolving a curved
viscous boundary layer.

The analytic sphere and the sealed Suzanne surface serve both transport
and rendering. The solver guards particle trajectories at 0.205 cell widths
from the surface. Suzanne uses a narrow-band distance grid at four times
the fluid resolution per axis. The optional trajectory audit tests the
actual triangles independently.

## Rendering

gsplat projects the 3D Gaussians, bins them into tiles and sorts them in
depth. A Warp pass integrates optical depth front to back, including faint
splats up to four standard deviations from their centers. A sample of depth
`tau` has opacity `1 - exp(-tau)`. The Biplume optical mass scales with
the time between emissions and the inverse sampling rate. The other scenes
use each parcel's nominal volume.

Biplume uses two filtered light-space grids and a gray background. The
obstacle views use three shadow grids, ray-tested surface depth and 2×
supersampling along each axis. At the first opaque hit the remaining
transmittance weights the surface color. Shadows use filtered voxels,
and the renderer omits multiple scattering.

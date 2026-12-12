# Optics, emission and checks

## Scope and references

This is an independent PhysStudio demonstration of gravitational lensing and disk motion in three dimensions. [NASA Goddard's disk visualization](https://svs.gsfc.nasa.gov/13326/) informed the descending camera and the high and low images of the same disk. [NASA's binary visualization](https://svs.gsfc.nasa.gov/13831/) informed the alternating foreground lens and the separate color palettes. NASA imagery served only as a visual reference. All the sky, disk and source data in the films come from the local procedural generators.

The optical metric follows the Schwarzschild example in [Perlick, *Gravitational Lensing from a Spacetime Perspective*](https://link.springer.com/article/10.12942/lrr-2004-9). [Bruneton's technical report](https://ebruneton.github.io/black_hole_shader/paper.pdf) and [reference project](https://github.com/ebruneton/black_hole_shader) describe disk intersections, relativistic intensity changes, beam tracing, precomputed deflection tables and star filtering. This implementation directly integrates individual rays in Cartesian coordinates and uses stratified exposure samples and finite-width sources. No shader source, tables or rendering assets from those projects are needed.

## Optical trajectories

Distances and times are in units of $GM_1/c^2$ and $GM_1/c^3$. Each camera is a statically oriented local perspective observer at its sampled position. The camera path selects a series of such views, with no additional aberration from its cinematic motion. For a body of mass $M$, set $\rho=|x-C|$, $u=M/(2\rho)$. The isotropic Schwarzschild metric has lapse $(1-u)/(1+u)$ and spatial line scale $(1+u)^2$. The backward null path projected into space therefore obeys

$$
 n=(1+u)^3/(1-u),\quad
 dx/ds=v,\quad dv/ds=g-v(v\cdot g),\quad
 g=\nabla\log n=-\frac{(x-C)u(4-2u)}{\rho^2(1-u^2)}.
$$

The CUDA solver uses RK4 with Euclidean step $0.115\min_i\rho_i$ and normalizes the tangent after each step. A cubic Hermite interpolant and one Newton refinement locate equatorial crossings. The trace terminates at radius $0.87M$ for captured rays, well inside the photon sphere and outside the isotropic horizon. Outgoing rays beyond 512 primary units receive a first-order deflection correction along a straight asymptote. A fixed 440-step guard bounds the work near critical paths. The convergence sweep allows 1,400 steps for finer integration.

For Mutual Eclipse, the saved relative orbit has separation 46, masses 1 and 0.63, angular speed $\sqrt{1.63/46^3}$, and a phase range of −0.13 to 3.20 radians. Playback slows near conjunction. The camera follows the midpoint. Each exposure sample interpolates adjacent stored states, freezes both positions during propagation, and uses $n=n_1 n_2$, adding the two log gradients. This heuristic omits gravitational radiation, spin, orbital evolution during propagation and the full binary spacetime. It is useful for visualizing mutual deflection. It should not be used to infer merger dynamics or quantitative relativistic binary observables.

## Disk and galaxy

With $r=\rho/M$ define the dimensionless circumferential radius $R=r+1+1/(4r)$. A Warp kernel transports a seeded periodic scalar field in log radius and angle by sampling the original state at $\phi-t/(M R^{3/2})$. Each ring has a fixed radius. Seven anisotropic noise scales initialize the bright streaks. The generated texture represents emissivity fluctuations, without magnetohydrodynamics or radial inflow. A midpoint estimate of $\int n\,ds$ relative to the central camera distance shifts emission time at each hit, so different paths can see different orbital phases.

Emission begins at $R=6$. The base radial flux is proportional to $R^{-3}(1-\sqrt{6/R})$. Local circular speed is $1/\sqrt{R-2}$. For backward ray direction $v$ and emitter velocity $V$, a single static lens uses frequency factor $\sqrt{1-3/R}/[(1+v\cdot V)\alpha_\mathrm{obs}]$ with observer lapse $\alpha_\mathrm{obs}$. Brightness includes its fourth power. The binary applies this rule locally, an approximate bulk velocity correction and a common primary-mass lapse. Disk opacity, emission near tangential paths through the photon sphere, temperature colors and highlight rolloff are artistic parameters. The output is a visualization with RGB grading, without radiometric calibration.

The second scene has no disk or added photon-sphere emission. A fixed procedural galaxy lies in the positive Y direction. The final escaped direction samples this source and the star panorama. Frame 96 centers the galaxy. The resulting ring is the extended image of the distant source. Its angular scale differs from the critical shadow.

The film uses a 4 by 4 subpixel grid with stratified exposure times across 0.38 frame intervals. PyTorch applies multiscale glare and a fixed tone curve. Finite sampling may leave fine shimmer near critical images. All three shots are encoded at 24 fps with H.264, 4:2:0 chroma and BT.709 metadata.

## Evidence

The camera tests sweep 2,401 impact parameters spanning $3\sqrt3\pm0.003$, then trace eight off-critical rays. At both observer distances, 28 and 77, the production step yields a numerical transition midpoint within $2.71\times10^{-7}$ relative to $3\sqrt3$. This is a sampled shadow test with a grid spacing of 0.0000025. Across the eight additional rays the largest deviation from the 0.036 step reference is $3.72\times10^{-5}$ radians. These checks apply to the single-lens integrator only.

The orbit test verifies separation, barycenter, phase increments against physical time and the primary speed. The Warp transport test compares one sine mode against its analytic solution at three times with maximum absolute error below 0.000012. See [validation](VALIDATION.md) and the [run guide](README.md) for reproduction details.

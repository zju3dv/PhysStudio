# Yield, flow and impact

## Dispensing

The [paste](engines/solve_paste.py) and [ketchup](engines/solve_ketchup.py) solvers prescribe a squeeze and a nozzle path. The squeeze displaces volume S in a compliant chamber. At each step the solver uses bisection to find a nonnegative gauge pressure p satisfying

    C p + Δt Q(p) = max(0, S − V).

Here C is compliance and V is cumulative discharge. For tube length L and radius R, the local Herschel–Bulkley rate is γ(s) = [max(0, ps/(2L) − Y) / K]^(1/n). The volume rate is π times the integral of s²γ(s) from 0 to R. A 24-cell midpoint rule evaluates the integral. The center of the flow can remain unyielded while the outer material shears.

| Parameter | Toothpaste | Ketchup |
| --- | ---: | ---: |
| Bore radius × length, mm | 2.25 × 10 | 2.8 × 17 |
| Yield stress Y, Pa | 42 | 22 |
| Consistency K, Pa sⁿ | 7.75 | 4.8 |
| Exponent n | 0.44 | 0.47 |
| Grid spacing, mm | 0.50 | 1.08 |
| Playback slowdown | 3× | 2× |

Each rendered interval spans 192 substeps. The solver injects particles when the volume ledger crosses half-particle thresholds. A quadratic stencil transfers stress impulses, velocity and affine motion between material points and a background grid. The grid accounts for gravity, bed contact and the moving outlet. A rotating elastic trial stress undergoes a radial correction above yield. Five Newton updates estimate the plastic rate. In toothpaste a transported structure variable recovers over 0.38 s and weakens in fast deformation. This lets freshly extruded material flow and subsequently hold its shape.

Marching cubes extracts the visible surface from a particle density field. The material ledger and enclosed mesh volume are separate diagnostics. The vented chamber approximation omits pressure feedback from the emerging jet. Detachment and fine strands depend on grid spacing.

## Cornstarch suspension

The [impact module](engines/impact.py) uses two visible pistons of mass 0.16 kg. A servo presses the left piston slowly. The right piston drops under gravity between catches. A third simulated lane repeats the impact with frictional activation disabled. That control has a 33 mm mechanical stop.

The model integrates squeeze flow under the piston with radial and vertical quadrature. A local contact fraction responds to the fourth power of the positive strain rate relative to 17/s. Its activation and decay times are 1.35 and 27 ms. A relaxing compressive stress grows with the activated fraction. The resulting reaction couples to the piston. A 60-cell annulus carries outward displacement and free-surface waves between radii 18 and 48 mm. Integration uses 1/36,864 s steps. Output samples cluster around impacts, giving a mean slowdown of 4×. Use `sample_time_s` to interpret forces.

These reduced equations omit three-dimensional jamming fronts, entrained air and splash breakup. The parameters are illustrative. The [method references](references/sources.json) cover affine particle transfers, frictional activation and impact experiments. The grid stencil and surface reconstruction also follow patterns in the repository's Snowy GS and Robot Pouring examples.

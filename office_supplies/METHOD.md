# Office Supplies models

Geometry uses millimetres, time uses seconds and effective reaction forces use newtons. The three solvers share a script and use different substep counts. The stamp uses SciPy to construct surface fields before contact integration.

## Models and controls

### Stapler

A hinged magazine travels first, followed by a blade. Two 16-segment planar rods share the captive crown. Each CUDA thread advances one leg, with 28 sequential projection sweeps per substep. Axial distance, angle energy, channel walls, anvil normal contact and an underside ceiling constrain each leg. A 0.065 rad elastic window bounds the local recoverable angle. The excess updates the permanent rest turn. The paired elastic run disables that update. The die still constrains the elastic legs. Compare the plastic turn to isolate permanent bending. The paper has ideal puncture channels and retains the crown on withdrawal. The model omits puncture fracture and magazine spring dynamics. The legs array stores inward travel and vertical position relative to the anvil. Frames 39–112 use a physical section through the stack, housing and die to expose the same wire.

### Paper clip

A continuous formed Gem blank has transverse nodal motion. The rear bight is gripped and translated by tweezers. A discrete curvature gradient, twist restraint, paired distal bow springs and lumped damping evolve the jaw gap. Contact projects the two jaws onto opposite sides of the rounded edge region. The contact impulse bounds frictional momentum transfer to a sliding 8 g stationery bundle. A unilateral stop holds registration on insertion, then a reverse stroke tests the grip. The comparison repeats the same motion with zero friction. The small-deflection reduction freezes in-plane shape and assigns the entry side of each jaw. Nominal pitch, scaled inertia and effective bending and torsional compliance make forces approximate. The blank array records planar coordinates and jaw side, z stores the response, slide is the boundary and card is the solved displacement.

### Rubber stamp

A procedurally engraved mountain sunrise, lake, firs and woven border define the rubber face. A 512 by 512 shear-coupled Kelvin–Voigt foundation advances with compressive hardening and a nonpenetration reaction against a rough paper topography. Positive pressure above a wetting threshold depletes the remaining transferable fraction. Accumulation is irreversible. A second stroke with 2 mm extra clearance checks for deposition without contact. The die moves laterally only after separation. Rubber has one normal degree of freedom per cell, with small-angle registration and no solvent transport or paper compliance. The rendered perimeter uses a radial bulge estimated from the local mean compression. The carved mesh follows compression in 0.005 mm units with a 16-count offset. Ink is an 8-bit per-vertex pigment field on the receiving paper. The print area trace integrates fractional coverage.

## Diagnostics

The time traces and control summaries are reductions of GPU results. The CPU builds geometry and actuator schedules, serializes samples and computes diagnostics. No CPU dynamics fallback is provided. The checks test numerical regression. Force calibration would require hardware measurements. To vary controls, change the paired runs in stapler(), paperclip() or stamp() in solve.py and regenerate the cache and metrics together. The default seed is 7241.

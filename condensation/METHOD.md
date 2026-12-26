# Water on a surface

## Surface coordinates

All three solvers keep a 576 × 576 grid of film volumes and a list of larger drops. Lengths use millimetres, volumes use mm³ (µL) and time uses seconds. Each output interval covers 12 steps of 1/288 s. The stored timestamp is the last boundary sample applied to that frame.

| Scene | Chart | Initial film input rate | Random seed |
| --- | --- | ---: | ---: |
| Cola | Periodic circumference at 32 mm reference radius | 0.00068 mm/s | 8257 |
| Mirror | 160 mm square | 0.0034 mm/s | 8258 |
| Wiper | 360 mm windshield patch | 0.00028 mm/s | 8259 |

The bottle radius R changes with height z. A cell of side Δ in the flat chart covers area Δ² (R/32) √(1 + (dR/dz)²) on the glass. The [shared model](engines/model.py) defines the radius profile and contact paths. The solver accounts for the periodic seam when measuring distances between drops.

## Where the water goes

A prescribed vapor supply feeds the film and seeds droplets. Site exposure and random pinning vary across the glass. On the mirror the steam pulse fades after 1.25 s. The windshield also receives discrete rain deposits. No heat equation or airborne splash calculation is involved.

The cap volume law is V = π × 0.70 × (3 + 0.70²) r³ / 6. The gravitational drive per unit contact width grows with r². Drops depin when that drive exceeds a local threshold. Motion lowers the threshold, and shedding transfers volume back into the film. Larger neighboring drops can absorb smaller drops. The binned search limits work in dense clusters and may defer a merge.

The film update transports volume downhill at a speed proportional to thickness squared, capped at 84 mm/s. Lateral redistribution smooths steep gradients. Open boundaries send outgoing water to a separate accumulator. The fingertip pushes water toward the edge of its footprint. The pivoting blade gathers it into a ridge and leaves a thin residue. Captured droplets contribute to the film budget.

## From state to image

The renderer builds refracting caps from the recorded drop IDs, velocities and footprints. The film controls surface roughness and normal detail. Cycles uses a water index of 1.333 and glass index of 1.48. Seed 183 controls render sampling. The camera, glove, windshield assembly and reflected surroundings are procedural. Prescribed contact trajectories and accelerated growth limit comparisons with measured drying or wetting rates.

## Controls

Set `DEW_MERGE=0` to disable coalescence, `DEW_WIPE=0` to disable liquid transport by the tools, or `DEW_GRAVITY=0` to suppress gravitational drainage. `DEW_CONDENSE=0` leaves initial water and the independent windshield rain supply in place. `DEW_RAIN`, `DEW_HYSTERESIS` and `DEW_SEED` adjust rain, the moving threshold reduction and the seed. Use a fresh output directory for each run.

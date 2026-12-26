# Garment model

Two cut panels share seam vertices. Each shirt has four openings and the
trousers have three. Distances are metres with Y up. The controller moves
sparse grips and supplies rigid collider poses. The external
[NeDO solver](https://zhoujingyu.com/nedo.pdf) advances the remaining vertices
with gravity, self-contact, body contact and friction. A change of grips
refreshes contact data and retains positions, velocity and optimizer history.

| Scene | Density (kg/m²) | Bending coefficient | Body / cloth friction | Damping (1/s) |
| --- | ---: | ---: | ---: | ---: |
| fold | 0.255 | 0.00011 | 0.82 / 0.42 | 1.60 |
| hanger | 0.195 | 0.00016 | 0.64 / 0.46 | 0.49 |
| trousers | 0.300 | 0.000145 | 0.74 / 0.46 | 1.32 |

- **Fold.** The controller turns the left edge, the right edge and then the hem
  onto a fixed tabletop. Temporary crease anchors are included in the 20, 20 and
  23 constrained vertices. The last grips release at frame 167.
- **Hanger.** The hanger starts inside the torso, with its stem in the neckline.
  Twelve shoulder points release at frame 28. The shoulder solid and neck
  ferrule move together as the hanger lifts and translates.
- **Trousers.** Four grips suspend 32 vertices in a shallow sling for 42 settling
  intervals. The cuffs lead the waist over a stationary rail of radius 21 mm.
  The cuff grips release at frame 103, leaving 16 constrained vertices. The waist
  grips release at frame 134. The visible clamps, wires and rack legs are props.
  Only the rail participates in rigid contact.

All scenes use 13 substeps per 1/24 s interval and 9.81 m/s² gravity. The shirts
use eight learned iterations per substep and the trousers use twelve. Blender
maps (x, y, z) to (x, −z, y). Surface subdivision, thickness, wash, stitching and
pocket details affect shading and appearance only. The trousers use the same
cut coordinates for both panels, so pocket details repeat on both sides.

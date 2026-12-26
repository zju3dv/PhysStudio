# Pillow model

Two rectangular panels share vertices along three seams. The open end already
surrounds part of the rigid core at frame zero. The core moves while sparse
targets on the cover advance along its axis. The support under the pillow is a
second fixed collision body. Coordinates are metres with Y up.

| Scene | Core length × width × height (cm) | Body friction | Rim control |
| --- | --- | ---: | --- |
| sleeve | 66 × 41.8 × 13.6 | 0.27 | 20 vertices, free from frame 154 |
| cushion | 44.5 × 44.5 × 15.8 | 0.32 | 20 vertices, free from frame 162 |
| bolster | 61.5 × 18.2 × 18.2 | 0.24 | 12 vertices held through frame 191 |

The square cushion starts at an angle, then straightens as the two corners
advance at different times. On the bolster, prescribed points stand in for a
drawstring. The model excludes compression of the filling and hand contact.

The external [NeDO solver](https://zhoujingyu.com/nedo.pdf) advances 12 substeps
per 1/24 s interval, with 15 learned iterations each. Twelve intervals with
stationary controls let the cloth settle before frame zero. Releasing the rim
changes the pin mask and refreshes contact data while retaining the state.
Fabric density is 0.185 kg/m². Gravity is 9.81 m/s². Body and cloth contact
radii are 4.5 and 2.8 mm. The cloth friction coefficient is 0.40.

Blender maps (x, y, z) to (x, −z, y), reconstructs quads, subdivides once and
adds 0.85 mm of visible thickness. Piping follows the saved panels. Motifs
use rest coordinates. The camera smooths its framing over the saved sequence,
so shortening the simulation can change the crop.

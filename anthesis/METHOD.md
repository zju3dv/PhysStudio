# Growth and bending in Anthesis

## Scope and sources

[Gao et al., Predictive 4D Generation with Latent State Machines](https://yuegao.me/lsm/)
generate a trajectory from an input image in either time direction. Their
[paper](https://yuegao.me/lsm/static/pdfs/LSM_NeurIPS_2026.pdf) describes a
procedural Blender benchmark with five species. The
[project video](https://yuegao.me/lsm/static/videos/growth.mp4) motivated the
bud-to-bloom framing and the choice of lily, rose and dahlia here. Anthesis
is an independent forward model. Its inputs are species, seed, reservoir
level and relative bending stiffness. It uses no learned state, input-image
inversion, reference meshes or frames from that benchmark.

[Ijiri et al., Surface-based Growth Simulation for Opening Flowers](https://takashiijiri.com/papers/ijiri_GraphicsInterface08_FlowerOpening.pdf)
inspired the separation of elongation and changes in rest bending.
[Liang and Mahadevan, Growth, geometry, and mechanics of a blooming lily](https://pmc.ncbi.nlm.nih.gov/articles/PMC3078366/)
describe a role for differential marginal growth. Here axial changes drive a
reduced strip solve, while surface cupping and edge waves are prescribed.
The equations and constants below are animation design choices. They have
no species-specific material calibration.

## Development

Distances are in mm, angles in radians and developmental time in [0, 1].
A seven-second film compresses the full interval. The model starts with
existing leaves, organs and a closed bud. All organs retain their identities.
The first whorl index is 0 for sepals or bracts, 1 for the outer petals.
The seed perturbs lengths, angular offsets, widths and activation times.

Each strip has 24 axial cells. Given the base supply W, cell pressure p starts
at 0.77 W. Set the base ghost value to W and copy the last cell into the tip
ghost for zero flux there. The default uses 6144 forward Euler steps. With S the cubic
smoothstep clamped to [0, 1], r = (t − onset) / span, and s the cell center
on the unit material interval, the scalar model is

```text
D = S(4r) (1 − S(4(r − 0.78)))
dp[j]/dt = 5 N² (p[j−1] + p[j+1] − 2 p[j]) − (0.32 + 0.47 D) p[j]
Y = clamp((p − 0.23) / 0.70, 0, 1)
dg/dt = 38 Y max(0, S((r − 0.10 s) / 0.90) − g)
da/dt = 33 Y max(0, S((r − 0.36 − 0.10 s) / 0.66) − a)
```

The default diffusion number is 0.46875. Increasing `--steps` reduces it.
Growth g and the delayed apical response a
start at zero. They use the previous pressure and never decrease. The sink
follows an activation envelope. Pressure is a dimensionless proxy, with
no vascular network or mechanically coupled water uptake. A second clock
t min(1, W / 0.88) prescribes stalk extension, leaf growth, head tilt,
corolla scale and lily reproductive development.

## Elastic response

For nominal grown length L including current overall scale, segment length
is L (0.86 + 0.14 g) / N. The rest rotation increment is
B + g P + a A, where B, P and A are differences along the profiles defined
in `model.fields`. Each strip bends in a radial plane. Integrate its
tangent (sin θ, cos θ) from a fixed root. Positive θ points outward.

The reverse sweep in `solver.equilibrium` accumulates a phenomenological
gravity load from distal lever arms and the axial projection of gravity.
Each strip compares its angles to the closest azimuth in each adjacent
whorl. A one-sided penalty opposes overtaking beyond a spacing allowance.
The accumulated load and penalty modify the rest increments in inverse
proportion to N (1.15 − 0.74 s) times the stiffness multiplier. The base
hinge has twice the compliance. The update blends the integrated new
angles with the old angles at weight 0.47 min(1, stiffness).

The solver checks the largest angle update every 16 iterations, stopping
below 1e−5 rad and raising an error after 160 iterations. Default films took
16 iterations at every sample. Positions use the angle at the start of the
last iteration. The stored residual measures the angular change per iteration.
There is no inertial tissue model. Geometry follows the growing
rest shapes with load-dependent elastic corrections.

## Surfaces and limitations

`geometry.botanical` fits cubic curves to the midribs, wraps transverse
arcs around the bud, and adds twist, cupping, pigmentation and rim detail.
The strip solver sees an angular proxy for crowding. It does not constrain
the full surfaces, enforce friction or perform continuous collision
detection. Neighboring petals can cross even when the midribs stay clear
of the floral axis. In particular the dahlia bud and the rose have
intersecting surface patches. The model is suitable for growth animation
and parameter comparisons. It does not establish collision-free shell
mechanics or predict a real flower's time to bloom.

Cycles uses actual deforming quads, pigment and height maps in material
coordinates, a translucent component, four area lights, AgX, depth of
field and a 74 mm lens sweeping 75 degrees. Each mm maps to 0.01 studio
units. A fixed procedural backdrop appears only to camera rays. The
OpenUSD export retains positions in mm with simple preview colors.

## Saved arrays

| Name | Layout and meaning |
|---|---|
| `params` | Strip rows of azimuth, base radius and height, length, half-width, depth, whorl, count, onset, span, jitter, phase |
| `pressure`, `grow`, `apex` | Time × strip × cell fields p, g and a |
| `angle`, `contact` | Tangent angle and magnitude of net angular penalty input per cell |
| `rz` | Time × strip × 25 × 2 midrib positions in local radial and axial coordinates |
| `time`, `age`, `size`, `residual` | Sample time, supply-scaled clock, head scale and largest final angle update |
| `stem`, `rotation` | World stem centerline and local-to-world flower frame at each sample |

Reconstruct a frame from a state directory without loading Blender.

```python
import json
from pathlib import Path
import numpy as np
from anthesis.geometry import botanical

folder = Path("outputs/anthesis/rose/states/rose")
config = json.loads((folder / "config.json").read_text())
state = dict(np.load(folder / "states.npz"))
points, attributes = botanical(config, state, len(state["time"]) // 2)["rose"][0]
# points has shape (36, 55, 31, 3) in world millimetres
```

# Baking and Cooking models

The bread and cookie presets select `solve.py`. The pancake preset selects `solve_pancake.py`. Each script accepts all three scene names. The [presets](presets.json) preserve the revisions used for the recorded measurements.

## Model

This is an original reduced model for animation. Its rate constants are effective parameters, without a fit to a particular recipe or experiment. Lengths are mm and temperatures are degrees Celsius. The independent variable is normalized cooking time τ, corresponding to nominal durations of 1500, 660 and 105 seconds respectively. The initial food temperature is 23 °C. Four explicit steps of 1/572 separate consecutive saved frames. GPU integration and surface reconstruction use float32 on cuda:0.

The reference mesh has 216 rings and 896 rays. Each ray runs from the origin to a perturbed circular or elliptical boundary. An areal coordinate labels material, so the original cuts, weak paths, gas nuclei and texture coordinates follow the same dough. NumPy and SciPy generate stationary, correlated heterogeneity, distances to defects and bubble neighborhoods before integration. The seeds are 68122, 68123 and 68124 in scene order. The renderer uses the scene seed plus ten for props and inclusions.

### Heat, water and chemistry

A column has skin temperature T, bulk temperature B, available surface water W and irreversible set fraction S. With effective top and base exchange rates a and b, local heating multiplier f, exchange c, evaporation coefficient k and latent cooling L, the update approximates

```
e  = k f W smoothstep(72, 116, T)
B' = b f (Tbase - B) + 0.4 (T - B)
T' = a f (Tair - T) + c (B - T) - L e + 14 Δgrid T
W' = 8 Δgrid W - e
S' = 5.2 (1 - S) smoothstep(68, 98, 0.72 B + 0.28 T)
```

The base temperature is an effective bulk heating target, distinct from metal temperature. Air and bulk targets at default heat are (228, 110), (196, 110) and (23, 136) °C. Edge exposure and patchy heat transfer vary the local flux. The pancake heats chiefly from beneath. The four-neighbor graph Laplacian has periodic azimuth and no through-edge exchange. It regularizes in material coordinates and does not represent a spatially uniform SI diffusivity. Browning integrates a positive excess temperature weighted by local dryness and unreacted fraction. For pancake the excess is measured in the bulk with stronger edge contribution.

### Volume, flow and fracture

Gas dilation G relaxes toward a temperature-activated local capacity. Residual moisture and unset fraction limit the rate. Damaged cookie crust vents excess gas. The column height before surface relief is

```
h = h0 (1 + G - 0.045 (1 - W)) / exp(A)
```

Here A is logarithmic area strain. The cookie behaves as an extensional Bingham layer. The driving load is depth relative to 30 mm, the yield threshold is 0.07 + 0.44 S, and mobility rises with melting and falls with drying and set. Pancake batter uses a lower reference depth and a higher yield threshold. Bread's constrained lateral strain is driven by gas dilation. Neighbor coupling regularizes A. Integrating the positive area ratio J = exp(A) along each ray determines positions. For ring j starting at zero, the squared radial stretch is the cumulative sum of (2j+1)J divided by (j+1)². This exactly closes the discrete reference-area budget before local relief. Height responds to the same J.

A dimensionless Maxwell tension accumulates from extension, gas growth and drying contraction, relaxing faster in soft or damaged regions. Irreversible damage grows when tension plus neighboring damage assistance exceeds the heterogeneous local toughness. In bread the weak regions follow three finite curved scores. Local opening depends on damage and gas, lifting one lip more than the other. In cookie dough the weak paths follow a perturbed cellular boundary network. Their width, depression and ridges emerge with damage. The model prescribes potential paths and resolves their activation as surface relief. It does not split mesh topology or solve a 3D fracture problem.

Pancake has 265 individually seeded cavities. Each integrates a normalized gas volume from the local bulk temperature and set-dependent mobility. A critical volume increasing with set triggers irreversible rupture. Gas then vents exponentially and the hole relaxes at a rate reduced by set. A cap with radius proportional to the cube root of volume, an annular rim and a residual crater displace the skin. The cavities are a surface population superposed on mean bulk dilation, without tracking the mass of individual gas species.

### Rendering

Cycles uses OptiX GPUs only, OptiX denoising, a persistent scene and a single closed food mesh updated in place. One Blender unit represents 100 mm. The last ring rounds under to the contact plane. Angular and radial geometry come from the cache. Material coordinates anchor procedural pores, grain and flour. Dryness, set, browning, lip height and exposed crumb drive the Principled material. Cookie morsels follow material anchors, with approximate immersion and temperature-dependent gloss. They are passive inclusions. Parchment, stone, oven hardware, pan and small scattered particles are procedural set dressing. A perspective camera moves on an eased arc with fixed frame-global timing.

## Controls and validation

Set any of these environment variables before the solver invocation. Defaults are 1 and the supported interval is [0, 1.2]. Compare against a default run with the same seed.

| Variable | Effect at zero |
|---|---|
| BAKE_HEAT | Both heating targets stay at room temperature. Pancake can still relax under gravity. |
| BAKE_GAS | Suppresses gas dilation and cavity growth. |
| BAKE_CREEP | Removes lateral creep and its contribution to tension. |
| BAKE_FRACTURE | Suppresses damage growth. The initial bread score remains visible. |

`reference.npz` holds the grid, seed, scene, reference columns and nuclei. Each frame NPZ contains `mesh` (x, y, z, opening, lip), `fields` (float16 snapshot in the order listed in metrics) and `cells` (gas volume, burst flag, residual hole). Non-pancake frames carry a single unused cell. Only the saved thermal and constitutive snapshots are reduced to half precision. Allow about 1.1 GB per scene. `metrics.json` stores controls, device, versions, source digest, timing, limitations and per-frame reference-area-weighted diagnostics.

Every output step checks finite values, temperature and phase bounds, positive surface height, increasing radial coordinates, monotone mean set and cumulative burst count. The integrated area ratio must agree with the deformed footprint ratio within 0.0001. The fastest linear smoothing term has a four-neighbor explicit weight of 144/572, below unity. These checks do not establish agreement with measured baking kinetics.

The table uses default GPU runs on a GeForce RTX 4090 for bread and cookie and a GeForce RTX 3090 for pancake. Maximum absolute area residual across all three sequences was 2.39 × 10⁻⁷.

| Scene | Frame 0 | Frame 60 | Frame 143 |
|---|---:|---:|---:|
| Bread maximum height, mm | 59.18 | 84.02 | 86.32 |
| Cookie width, mm | 62.19 | 86.00 | 86.22 |
| Pancake cumulative ruptures | 0 | 91 | 190 |

For visual review, inspect the initial contact line, onset of thermal expansion, late crack or cavity behavior and final toast. Check adjacent frames near ruptures for temporal continuity. The surface approximation omits overhangs above the rim, fully resolved interior crumb, explicit steam transport, internal chocolate mechanics and a dynamic pan or oven temperature solve.

## Cache reference

The NPZ arrays are indexed by `i = ring * 896 + ray`, with zero-based indices in increasing radius and counterclockwise angle. The reference file stores the following columns in `p`.

| Index | Meaning |
|---|---|
| 0–2 | Material x, y and initial column depth in mm before local relief |
| 3 | Edge exposure weight |
| 4–5 | Heat transfer and expansion multipliers |
| 6 | Signed distance to blade, distance to weak path (both mm), or distance divided by initial bubble radius |
| 7 | Local toughness |
| 8 | Fine roughness |
| 9 | Bread score weight, unused cookie placeholder, or zero-based bubble ID |
| 10 | Bread blister amplitude, unused cookie placeholder, or bubble radius in mm |

Pancake `nuc` stores the nearest column index, dimensionless gas source rate per unit τ, activation temperature in °C and nominal radius in mm. Gas volume, burst flag and hole amplitude in `cells` share the same row ID. In `mesh`, the first three components are mm and the two material weights are dimensionless. The `opening` diagnostic is a reference-area-weighted visibility measure and includes pre-existing scores. The reported height is the maximum skin elevation before adding chocolate pieces. The integrated area residual excludes the small underside rim used only for shading and contact closure.

For example, load one state from an existing cache without importing Warp or Blender.

```python
from pathlib import Path
import json
import numpy as np

def read_state(folder, frame):
    base = Path(folder)
    meta = json.loads((base / "metrics.json").read_text())
    with np.load(base / f"{frame:04d}.npz") as data:
        mesh = data["mesh"].reshape(*meta["grid"], 5)
        fields = data["fields"].astype(np.float32)
        by_name = dict(zip(meta["fields"], fields.T))
        return mesh, by_name, data["cells"]
```

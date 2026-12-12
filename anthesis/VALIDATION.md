# Anthesis validation

Run from the repository root with a fresh report path. Replace `cuda:0`
with `cpu` to check the CPU backend.

```bash
python -m anthesis.checks --device cuda:0 outputs/anthesis/checks.json
```

## Transport and elasticity

The checks compare the first pressure update with boundary flux minus
uptake, repeat the same run, turn off the water supply, reduce supply to
0.36, triple bending stiffness and disable the adjacent-layer penalty.
The tests also exercise soft tissue at stiffness 0.4 with only three
observations. CPU and RTX 3090 runs passed. The largest first-step
balance error was below 2.2e−7. With zero supply the growth fields stayed
zero and the largest midrib coordinate change was below 4e−6 mm.

| Scene | Midpoint growth at 1 | Midpoint growth at 0.36 | Stiffness effect (mm) | Layer effect (mm) |
| --- | ---: | ---: | ---: | ---: |
| Lily | 0.2408 | 0.1109 | 4.4522 | 0 |
| Rose | 0.3260 | 0.1853 | 0.7591 | 0.1121 |
| Dahlia | 0.4071 | 0.2141 | 1.0227 | 0.4485 |

Growth is the mean of the primary field over all strips and cells.
Effects are the largest change in a radial or axial midrib coordinate
at full bloom for stiffness and at the midpoint for layer exclusion.
The sparse lily had no active layer penalty at the sampled midpoint.
The 8,192-step limited-supply rose example also passed the state audit.

## Recordings and replay

All three public launcher commands completed five frames at 320 × 180
through Warp, Cycles OptiX, encoding, decoding and local player generation.
The five-frame lily also passed an OpenUSD export and read-back check.

Recomputing all 168 samples per species reproduced the parameter tables,
all 12 state arrays, camera audits and 13 procedural maps exactly. The
largest segment length error was below 4.3e−6 mm and the largest final
angle update below 2.7e−6 rad. The smallest margin to the frame boundary
for the petal and reproductive surfaces was 7.37% of the image dimension
or more. The camera intentionally crops the lower stalk.

Blender 4.0.2 rendered nine 1920 × 1080 checks in the original preview
order (167, 82, 12). The largest mean absolute error per image was below
0.035 on the 0–255 RGB scale, with a maximum channel difference of two.
A separate replay in chronological order (0, 84, 167) had a largest mean
error below 0.14 and a peak local difference of 68. Rendered pixels can
vary with render order even with identical simulated geometry.

## Contact scope

The solver penalizes angular overtaking between nearby layers.
A triangle intersection check at eight stages found crossings between
petal surfaces. At the worst sampled stage for each plant, 0.66% of lily,
7.88% of rose and 21.50% of dahlia petal quads touched an intersection
with another petal. These counts depend on the surface tessellation.
They measure neither penetration depth nor visible area. Use this model
for animation and parameter comparisons. See [the method](METHOD.md)
for the geometric and material assumptions.

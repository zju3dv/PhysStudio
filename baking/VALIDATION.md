# Baking and Cooking validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`bread`](references/bread/metrics.json) | Maximum height rises from 59.18 to 86.32 mm over 1500 seconds of nominal baking time. | Check positive radial spacing, closure of the area budget and over 15 mm of rise. |
| [`cookie`](references/cookie/metrics.json) | The cookie grows from 62.19 to 86.22 mm wide over 660 seconds. Mean damage reaches 0.307. | Check a width gain above 15 mm and mean damage above 0.1. |
| [`pancake`](references/pancake/metrics.json) | Of 265 seeded cavities, 91 have ruptured at frame 60 and 190 by frame 143. | Check cumulative bursts, progression after frame 60 and bounded phase fractions. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python baking/verify.py baking/references/bread
python baking/verify.py baking/references/cookie
python baking/verify.py baking/references/pancake
```

The verifier compares the recorded solver digest against the solver selected in the table. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `source_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `bread` | [solve.py](solve.py) | 4 | [18](references/bread/render_1080_18_0000_0143.json) |
| `cookie` | [solve.py](solve.py) | 4 | [18](references/cookie/render_1080_18_0000_0143.json) |
| `pancake` | [solve_pancake.py](solve_pancake.py) | 4 | [18](references/pancake/render_1080_18_0000_0143.json) |

The verifier checks all 144 diagnostic rows. The scene-specific thresholds in the table apply to the default multipliers. The solver checks individual columns before saving each snapshot. These checks do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

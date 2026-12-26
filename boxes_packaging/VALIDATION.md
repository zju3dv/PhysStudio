# Boxes and Packaging validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`carton`](references/carton/metrics.json) | The dust flap retains an 88.42° plastic set. The elastic comparison ends at 0.002°. | Check the order of the 45° crossings and require all four final angles to lie within 3° of 90°. |
| [`pizza`](references/pizza/metrics.json) | The tongue catches at frame 112 with a peak insertion of 25.49 mm. The lid ends at 0.38° versus 35.01° without the stop. | The tongue must pass 22 mm and the lid must stay within 2° of closed after venting. |
| [`unbox`](references/unbox/metrics.json) | All 57 bonds release by frame 96. At one second the outer flap is at 0.01° versus 154.56° without tape. | Both flap pairs must remain below 6° before release. The peeled length must increase monotonically to 252 mm. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python boxes_packaging/verify.py boxes_packaging/references/carton
python boxes_packaging/verify.py boxes_packaging/references/pizza
python boxes_packaging/verify.py boxes_packaging/references/unbox
```

The verifier checks the digest format. To confirm the solver revision as well, compare the SHA-256 of the script selected below with `solver_sha256` in the corresponding metrics. The sample limits link to Blender records with the renderer digest in `render_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `carton` | [solve_carton.py](solve_carton.py) | 64 | [18](references/carton/render_meta.json) |
| `pizza` | [solve.py](solve.py) | 64 | [22](references/pizza/render_meta.json) |
| `unbox` | [solve.py](solve.py) | 64 | [18](references/unbox/render_meta.json) |

The checks evaluate stored traces and control summaries. They do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

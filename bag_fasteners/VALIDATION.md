# Bags and Fasteners validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`ziplock`](references/ziplock/metrics.json) | The engaged fraction falls to 10.77%, then returns to 100%. Peak rail lift is 25.41 mm. | At frame 72 the seal must still be below 75% engagement. Check progressive closure under the roller. |
| [`zipper`](references/zipper/metrics.json) | The number of engaged pairs drops from 55 to 9 and returns to 55. The minimum pitch is 2.883 mm. | Check tooth spacing, separation and recovery to within two pairs of the initial count. |
| [`snack`](references/snack/metrics.json) | The number of failed sites grows from 3 to 61. At most three sites fail in one frame. The final opening is 11.42 mm. | Require irreversible progress across at least 15 frame intervals, with fewer than ten new failures per interval. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python bag_fasteners/verify.py bag_fasteners/references/ziplock
python bag_fasteners/verify.py bag_fasteners/references/zipper
python bag_fasteners/verify.py bag_fasteners/references/snack
```

The verifier checks the digest format. To confirm the solver revision as well, compare the SHA-256 of the script selected below with `solver_sha256` in the corresponding metrics. The sample limits link to Blender records with the renderer digest in `render_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `ziplock` | [solve.py](solve.py) | 24 | [24](references/ziplock/render_meta.json) |
| `zipper` | [solve_zipper.py](solve_zipper.py) | 24 | [18](references/zipper/render_meta.json) |
| `snack` | [solve.py](solve.py) | 24 | [22](references/snack/render_meta.json) |

The checks evaluate stored traces and control summaries. They do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

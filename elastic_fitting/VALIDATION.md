# Elastic Fitting validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`casefit`](references/casefit/metrics.json) | Hoop strain peaks at 2.29% and settles at 0.07%. The final inward lip reach is 1.775 mm. | Require more than 12 mm of travel, over one percentage point of strain recovery and a seated lip reach of 1.25–2.20 mm. |
| [`earbud`](references/earbud/metrics.json) | The aperture reaches 46.18% strain and retains 15.23%. The installed bore is 4.960 mm. | Require a peak above 25%, over 12 percentage points of recovery and a final bore of 4.90–5.10 mm. |
| [`oring`](references/oring/metrics.json) | Hoop strain falls from a peak of 28.77% to 5.59%. The seated inner diameter is 18.400 mm. | Require more than 11 mm of travel, over 13 percentage points of recovery and a final diameter of 18.25–18.85 mm. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python elastic_fitting/verify.py elastic_fitting/references/casefit
python elastic_fitting/verify.py elastic_fitting/references/earbud
python elastic_fitting/verify.py elastic_fitting/references/oring
```

The verifier compares the recorded solver digest against the adjacent `solve.py`. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `render_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `casefit` | [solve.py](solve.py) | 24 | [22](references/casefit/render_meta.json) |
| `earbud` | [solve.py](solve.py) | 24 | [22](references/earbud/render_meta.json) |
| `oring` | [solve.py](solve.py) | 24 | [20](references/oring/render_meta.json) |

The checks evaluate stored traces and control summaries. They do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

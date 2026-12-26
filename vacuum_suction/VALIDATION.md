# Suction Cups validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`glass`](references/glass/metrics.json) | The pane rises 162.33 mm and travels 510.11 mm. The vented control stays on the bed. | Require lift above 120 mm, settling within 1 mm of the bed and travel within 10 mm of the target. |
| [`repair`](references/repair/metrics.json) | The display opens by 0.2993 rad. Mean adhesive stiffness loss peaks at 98.95%. The first large gap after three seconds occurs at frame 103. | Check opening above 0.15 rad, adhesive damage and the negligible opening of the vented control. |
| [`hook`](references/hook/metrics.json) | The seal opens at frame 106 by the contact-fraction criterion. The load passes −200 mm at frame 109 versus 40 with the vent open. | Check pressure loss and the ordering of the vented drop, seal opening and nominal drop. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python vacuum_suction/verify.py vacuum_suction/references/glass
python vacuum_suction/verify.py vacuum_suction/references/repair
python vacuum_suction/verify.py vacuum_suction/references/hook
```

The verifier compares the recorded solver digest against the solver selected in the table. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `glass` | [solve.py](solve.py) | 400 | [18](references/glass/render_0000_0143_1080.json) |
| `repair` | [solve.py](solve.py) | 400 | [18](references/repair/render_0000_0143_1080.json) |
| `hook` | [solve.py](solve.py) | 400 | [18](references/hook/render_0000_0143_1080.json) |

The checks evaluate stored traces and control summaries. These checks do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

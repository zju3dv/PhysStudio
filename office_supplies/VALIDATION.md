# Office Supplies validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`stapler`](references/stapler/metrics.json) | The feet bend inward by a combined 7.827 mm. The final plastic turn is 145.89° versus 0° in the elastic control. | Check crown seating, leg closure, segment strain below 6% and permanent curvature. |
| [`paperclip`](references/paperclip/metrics.json) | The clip pulls the cards 8.000 mm. They remain stationary in the frictionless control. | Check jaw opening, load at frames 96–100 and less than 0.01 mm of motion without friction. |
| [`stamp`](references/stamp/metrics.json) | Peak compression is 0.878 mm. The print covers 566.92 mm² of the 614.01 mm² carved area. | Check compression recovery, nondecreasing ink coverage within tolerance and zero deposition in the clearance control. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python office_supplies/verify.py office_supplies/references/stapler
python office_supplies/verify.py office_supplies/references/paperclip
python office_supplies/verify.py office_supplies/references/stamp
```

The verifier compares the recorded solver digest against the adjacent `solve.py`. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `render_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `stapler` | [solve.py](solve.py) | 14 | [18](references/stapler/render_meta.json) |
| `paperclip` | [solve.py](solve.py) | 108 | [18](references/paperclip/render_meta.json) |
| `stamp` | [solve.py](solve.py) | 16 | [20](references/stamp/render_meta.json) |

The checks evaluate stored traces and control summaries. They do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

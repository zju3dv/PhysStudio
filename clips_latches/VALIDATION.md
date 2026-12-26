# Clips and Latches validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`cableclip`](references/cableclip/metrics.json) | Each arm bends 1.913 mm on entry. The cable center rises to 7.149 mm at frame 105 and settles at 5.580 mm. | Compare the loaded height with the controls that remove the lip or the reverse pull. |
| [`buckle`](references/buckle/metrics.json) | Entry bends each arm 3.173 mm. Travel is −0.819 mm at frame 88 and −25.000 mm after release. | Under load the shoulder holds within 1 mm of the seat. The punches must retract the arms to release the plug. |
| [`battery`](references/battery/metrics.json) | The tongue bends 1.884 mm during insertion. After release the cover opens to 19.97°. | Convert the opening angle to signed travel at a radius of 53 mm and check the retention and release controls. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python clips_latches/verify.py clips_latches/references/cableclip
python clips_latches/verify.py clips_latches/references/buckle
python clips_latches/verify.py clips_latches/references/battery
```

The verifier compares the recorded solver digest against the adjacent `solve.py`. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `render_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `cableclip` | [solve.py](solve.py) | 2048 | [18](references/cableclip/render_meta.json) |
| `buckle` | [solve.py](solve.py) | 2048 | [18](references/buckle/render_meta.json) |
| `battery` | [solve.py](solve.py) | 2048 | [18](references/battery/render_meta.json) |

The checks evaluate stored traces and control summaries. They do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

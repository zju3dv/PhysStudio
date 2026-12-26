# Cables and Connectors validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`usbc`](references/usbc/metrics.json) | The plug seats at 6.45 mm. Its depth exceeds the clip-free control by 1.487 mm at frame 109. | The tip must stay past 6.25 mm from frame 88 onward under a reverse load. |
| [`ethernet`](references/ethernet/metrics.json) | The catch adds 2.143 mm of insertion depth at frame 83. Pressing the latch releases the plug. | Check cam loading, recovery by frame 70, deflection at 98 and withdrawal beyond −8 mm. |
| [`ribbon`](references/ribbon/metrics.json) | Closing the bar changes the final angle by 75.63° and retains 1.081 mm more cable under load. | The bar closes below 1° and the seated cable maintains an arch above 3 mm. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python cables_connectors/verify.py cables_connectors/references/usbc
python cables_connectors/verify.py cables_connectors/references/ethernet
python cables_connectors/verify.py cables_connectors/references/ribbon
```

The verifier compares the recorded solver digest against the adjacent `solve.py`. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `render_sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `usbc` | [solve.py](solve.py) | 32 | [20](references/usbc/render_meta.json) |
| `ethernet` | [solve.py](solve.py) | 32 | [24](references/ethernet/render_meta.json) |
| `ribbon` | [solve.py](solve.py) | 48 | [20](references/ribbon/render_meta.json) |

The checks evaluate stored traces and control summaries. They do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

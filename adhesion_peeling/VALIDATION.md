# Adhesion and Peeling validation

Each scene links to the recorded CUDA measurements. Frame indices start at zero. These figures describe the simulated fixtures. Hardware and floating-point differences may affect the last digits.

| Scene | Recorded result | Regression checks |
| --- | --- | --- |
| [`protector`](references/protector/metrics.json) | The adhered area drops from 9023 mm² to zero. The last bond releases at frame 118. | Require monotone release and check the bonded area against the sheet area. |
| [`tape`](references/tape/metrics.json) | The attached area grows from 968 to 9620 mm². The winding shrinks from 9620 to 1872 mm². | Check monotone unwinding, retained supply and transfer to the support. |
| [`label`](references/label/metrics.json) | The bonded area grows from 2209 to 8871 mm², covering 91.7% of the label. | Check support clearance and require a gain exceeding 22% of the sheet area. |

## Check the archived reports

Run these commands from the repository root with the Python standard library. They require neither a GPU nor the large trajectory caches. To check a new solve, replace the final argument with the directory containing its `metrics.json`.

```bash
python adhesion_peeling/verify.py adhesion_peeling/references/protector
python adhesion_peeling/verify.py adhesion_peeling/references/tape
python adhesion_peeling/verify.py adhesion_peeling/references/label
```

The verifier compares the recorded solver digest against the solver selected in the table. Preserve the original file contents and line endings when checking a reference run. The sample limits link to Blender records with the renderer digest in `sha256`.

| Scene | Solver | Substeps per frame | Cycles samples |
| --- | --- | ---: | ---: |
| `protector` | [solve.py](solve.py) | 34 | [18](references/protector/render_0_144_1080.json) |
| `tape` | [solve.py](solve.py) | 36 | [18](references/tape/render_0_144_1080.json) |
| `label` | [solve_label.py](solve_label.py) | 72 | [18](references/label/render_0_144_1080.json) |

With a fresh simulation cache, `verify.py` also calls `verify_states.py` to check the saved geometry, bond transitions and roller contact. This additional check requires NumPy. The archived reports contain the area histories and summary measurements only. These checks do not rerun the dynamics, assess individual pixels or establish agreement with physical measurements. See [model assumptions](METHOD.md) for the limits of each comparison.

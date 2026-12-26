# Condensation validation

## Reference results

The recorded runs used Warp 1.6.2 on CUDA and Blender 4.2.9 LTS with Cycles OptiX. Frame numbers start at zero. These results test numerical consistency inside the models. They do not establish agreement with measured material properties. GPU reductions and render samples may vary between devices.

| Scene | Merges | Wiped bead volume, µL | Peak relative imbalance |
| --- | ---: | ---: | ---: |
| [Cola](references/cola.json) | 10,530 | 0 | 6.70 × 10⁻⁸ |
| [Mirror](references/mirror.json) | 1,931 | 13.637 | 2.04 × 10⁻⁸ |
| [Wiper](references/wiper.json) | 8,478 | 6,348.510 | 1.31 × 10⁻⁶ |

The validator checks cumulative water inputs, drainage and merger counts. At every frame it compares input volume with the sum of drops, film and drained water. The relative error must stay below 0.002. Wiped volume measures transferred water and already contributes to the ledger.

On a fresh simulation the validator also loads every frame, reconstructs the metric-weighted film volume, sums the droplet volumes, checks unique IDs and compares the contact pose with the model clock.

## Check the archived records

From the repository root, run the following with NumPy installed.

```bash
python -m condensation.audit_reference
```

This command checks source and log hashes, then reruns the metric checks in a temporary folder. It does not simulate, render or check per-frame geometry. The original NPZ states are generated on a fresh run. [Production records](references/production.json) list the original script hashes, render settings and archived media measurements.

| Scene | Solver revision | Render revision | Cycles samples |
| --- | --- | --- | ---: |
| `cola` | `s1` | `f1` | 26 |
| `mirror` | `s2` | `f1` | 20 |
| `wiper` | `s3b` | `f1` | 20 |

## Check a new simulation

The harness checks all saved states before rendering. To repeat those checks against the default output folders, leave Python assertions enabled and run the commands below. Adjust the paths for a custom output folder.

```bash
python outputs/condensation/cola/cola/source/validate.py outputs/condensation/cola/cola
python outputs/condensation/mirror/mirror/source/validate.py outputs/condensation/mirror/mirror
python outputs/condensation/wiper/wiper/source/validate.py outputs/condensation/wiper/wiper
```

The harness checks that every requested PNG exists, verifies the movie's dimensions, rate, pixel format, codec and decoded frame count with ffprobe, then decodes the complete stream with FFmpeg.

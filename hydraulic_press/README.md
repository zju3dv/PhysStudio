# Hydraulic Press

A moving platen folds an aluminium can, collapses the cells of a copper core and breaks a porcelain vase. The [original post on X](https://x.com/saturnddd/status/2134388371980226741) provided the visual reference.

| [Aluminium Can](../media/hydraulic_press/can.mp4) | [Copper Honeycomb](../media/hydraulic_press/copper.mp4) | [Porcelain Vase](../media/hydraulic_press/porcelain.mp4) |
| --- | --- | --- |
| ![Folded can](../media/hydraulic_press/can.jpg) | ![Copper core](../media/hydraulic_press/copper.jpg) | ![Porcelain vase](../media/hydraulic_press/porcelain.jpg) |

## Run

Follow [installation](../INSTALL.md). Use a CUDA GPU and Blender 4.2 with OptiX. Set
`BLENDER` to the executable path if Blender is outside your PATH. FFmpeg needs
libx264 and AAC. The third scene also requires PyBullet.

```bash
python -m pip install -r hydraulic_press/requirements.txt
python -m physstudio run hydraulic_press can --gpu 0
python -m physstudio run hydraulic_press copper --gpu 0
python -m physstudio run hydraulic_press porcelain --gpu 0
```

Each command writes a six-second, 1080 × 1080 film at 30 fps to
`outputs/hydraulic_press/<scene>/<scene>.mp4`. Use a new `--output` directory
for each run. Use `--dry-run` to inspect the invocation. A short run retains
the original spatial resolution and time steps. The first three frames show
the approach. Use at least 60 frames to include contact. Sound synthesis runs
only for full recordings.

```bash
python -m physstudio run hydraulic_press can --gpu 0 --frames 60 --width 512 --output outputs/can60
```

## Separate simulation from rendering

The solver records positions or rigid poses, platen clearance and contact
diagnostics. The renderer reads this cache without advancing the solver. Run
these commands in order to inspect a simulation before rendering it.

```bash
python -m hydraulic_press.harness --scene copper --gpu 0 --output outputs/core --stage simulate
python -m hydraulic_press.validate outputs/core/copper
python -m hydraulic_press.harness --scene copper --gpu 0 --output outputs/core --stage render
python -m hydraulic_press.harness --scene copper --gpu 0 --output outputs/core --stage encode
```

The shell solver runs in Warp. The vase combines Warp failure and contact
kernels with PyBullet rigid bodies. These are qualitative compression studies.
The reaction values are in solver units. See the [model](METHOD.md),
[checks](VALIDATION.md) and [asset notes](../ASSETS.md#hydraulic-press).

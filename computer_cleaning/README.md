# Computer Cleaning

Compare a blower and a brush on the same dusty keyboard, then follow a vacuum nozzle across a cooling fan and fin pack.

| [Bulb blower](../media/computer_cleaning/blower.mp4) | [Brush](../media/computer_cleaning/brush.mp4) | [Vacuum](../media/computer_cleaning/vacuum.mp4) |
| --- | --- | --- |
| ![Air jet over keys](../media/computer_cleaning/blower.jpg) | ![Brush fibers](../media/computer_cleaning/brush.jpg) | ![Cooling module](../media/computer_cleaning/vacuum.jpg) |
| 168 frames · 7 s | 168 frames · 7 s | 192 frames · 8 s |

## Run

Follow [installation](../INSTALL.md). Use Warp 1.6.2, a CUDA GPU with OptiX, Blender 4.2 with Cycles and FFmpeg with libx264. Set `BLENDER_BIN` to the Blender executable if it is outside your PATH. Run from the repository root.

```bash
python -m pip install -r computer_cleaning/requirements.txt
python -m physstudio run computer_cleaning blower --gpu 0
python -m physstudio run computer_cleaning brush --gpu 0
python -m physstudio run computer_cleaning vacuum --gpu 0
```

A fresh run writes a silent 1080 × 1080 film at 24 fps to `outputs/computer_cleaning/<scene>/<scene>.mp4`. The output includes trajectories and control statistics under `<scene>/`, images under `frames/` and settings in `render.json`. For CPU testing use `--gpu cpu` on the harness. This selects the Warp CPU backend and Cycles with OpenImageDenoise.

The following stages reuse a single run. Short renders keep the original simulation and matched control. Only the first requested frames are drawn and encoded.

```bash
python -m computer_cleaning.harness --scene vacuum --gpu 0 --output outputs/fan --stage simulate
python -m computer_cleaning.harness --scene vacuum --gpu 0 --output outputs/fan --stage render --frames 72 --width 512
python -m computer_cleaning.harness --scene vacuum --output outputs/fan --stage encode --frames 72
```

See the [models](METHOD.md), [checks](VALIDATION.md), [presets](presets.json) and [sources](references/sources.json).

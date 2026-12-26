# Paper Lab

Fold an A4 dart, tear an A4 sheet or pull an embossed tissue through a carton slot. The camera follows the saved geometry. The folds and the two fracture paths have different mechanical models.

| [Paper airplane](../media/paper_lab/airplane.mp4) | [A4 tear](../media/paper_lab/tear.mp4) | [Tissue extraction](../media/paper_lab/tissue.mp4) |
| --- | --- | --- |
| ![Dart on oak](../media/paper_lab/airplane.jpg) | ![Opening seam](../media/paper_lab/tear.jpg) | ![Tissue and grippers](../media/paper_lab/tissue.jpg) |
| 360 frames · 15 s | 168 frames · 7 s | 288 frames · 12 s |

## Run

From the repository root, follow [installation](../INSTALL.md) and install FFmpeg with libx264. Warp runs both the solver and the ray tracer. No Blender installation is needed.

```bash
python -m pip install -r paper_lab/requirements.txt
python -m physstudio run paper_lab airplane --gpu 0
python -m physstudio run paper_lab tear --gpu 0
python -m physstudio run paper_lab tissue --gpu 0
```

Use a fresh output directory for each run. Each command writes a silent 1080 × 1080 film at 24 fps to `outputs/paper_lab/<scene>/<scene>.mp4`. The output also contains the solver cache under `<scene>/`, lossless frames under `frames/` and the rendering parameters in `render.json`.

For a smaller test, use `--frames 12 --width 256`. The solver still computes the full trajectory to preserve loading, crack timing and camera framing. Only the requested prefix is rendered. Pass `--gpu cpu` to the harness for a slower CPU check. The stages below reuse one output directory.

```bash
python -m paper_lab.harness --scene tear --gpu 0 --output outputs/a4 --stage simulate
python -m paper_lab.harness --scene tear --gpu 0 --output outputs/a4 --stage render --frames 90 --width 512
python -m paper_lab.harness --scene tear --output outputs/a4 --stage encode --frames 90
```

See the [models and materials](METHOD.md), [checks](VALIDATION.md), [presets](presets.json) and [sources](references/sources.json).

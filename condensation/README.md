# Condensation

Follow drops as they grow on a cold bottle, collect under a gloved fingertip and ride the leading edge of a windshield wiper. Each film draws the drops and the wet film from the same water budget.

| [Chilled Bottle](../media/condensation/cola.mp4) | [Fogged Mirror](../media/condensation/mirror.mp4) | [Windshield Wiper](../media/condensation/wiper.mp4) |
| --- | --- | --- |
| ![Chilled Bottle](../media/condensation/cola.jpg) | ![Fogged Mirror](../media/condensation/mirror.jpg) | ![Windshield Wiper](../media/condensation/wiper.jpg) |

## Run

From the repository root, follow [installation](../INSTALL.md). The full pipeline needs an NVIDIA GPU with CUDA and OptiX, Blender 4.2 with Cycles, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if Blender is outside PATH. All geometry and materials are procedural.

```bash
python -m pip install -r condensation/requirements.txt
python -m physstudio run condensation cola --gpu 0
python -m physstudio run condensation mirror --gpu 0
python -m physstudio run condensation wiper --gpu 0
```

For a short render, choose a new output directory. The solver and state checks still run over the full recording.

```bash
python -m condensation.harness --scene cola --gpu 0 --frames 12 --width 512 --output "$PWD/outputs/condensation_preview"
```

The default movie contains 144 frames at 24 fps and 1080 × 1080 pixels. The output folder holds `<scene>.mp4`, `inspection.json` and a `<scene>/` subdirectory. That subdirectory contains the selected scripts in `source/`, one numbered NPZ file per frame, `metrics.json`, render settings and numbered PNGs in `frames/`.

## Revisions and checks

The three solvers capture separate revisions of the film and droplet updates. They share the surface model, renderer and validator.

The [presets](presets.json) map each scene to its scripts. The harness copies these files into the output under their original names, so local imports and source hashes stay consistent. To check the included metrics using only Python and NumPy, run `python -m condensation.audit_reference`. See [model details](METHOD.md), [validation](VALIDATION.md) and [software references](references/sources.json).

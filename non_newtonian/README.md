# Non-Newtonian Fluids

A ribbon of toothpaste holds its shape on a brush. Ketchup spreads in two passes. A cornstarch suspension resists a fast impact more strongly than a slow push. The first two scenes model yielding and shear thinning. The third compares three loading conditions, including a numerical control.

| [Toothpaste](../media/non_newtonian/paste.mp4) | [Ketchup](../media/non_newtonian/ketchup.mp4) | [Oobleck Impact](../media/non_newtonian/oobleck.mp4) |
| --- | --- | --- |
| ![Toothpaste](../media/non_newtonian/paste.jpg) | ![Ketchup](../media/non_newtonian/ketchup.jpg) | ![Oobleck Impact](../media/non_newtonian/oobleck.jpg) |

## Run

From the repository root, follow [installation](../INSTALL.md). The full pipeline needs an NVIDIA GPU with CUDA and OptiX, Blender 4.2 with Cycles, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if Blender is outside PATH. All geometry and materials are procedural.

```bash
python -m pip install -r non_newtonian/requirements.txt
python -m physstudio run non_newtonian paste --gpu 0
python -m physstudio run non_newtonian ketchup --gpu 0
python -m physstudio run non_newtonian oobleck --gpu 0
```

For a short render, choose a new output directory. The solver and state checks still run over the full recording.

```bash
python -m non_newtonian.harness --scene paste --gpu 0 --frames 12 --width 512 --output "$PWD/outputs/non_newtonian_preview"
```

The default movie contains 144 frames at 24 fps and 1080 × 1080 pixels. The output folder holds `<scene>.mp4`, `inspection.json` and a `<scene>/` subdirectory. That subdirectory contains the selected scripts in `source/`, one numbered NPZ file per frame, `metrics.json`, render settings and numbered PNGs in `frames/`.

## Revisions and checks

Each scene retains its solver revision and optical setup. The shared rendering entry point delegates to the matching scene script. The impact module supplies the cornstarch model.

The [presets](presets.json) map each scene to its scripts. The harness copies these files into the output under their original names, so local imports and source hashes stay consistent. To check the included metrics using only Python and NumPy, run `python -m non_newtonian.audit_reference`. See [model details](METHOD.md), [validation](VALIDATION.md) and [software references](references/sources.json).

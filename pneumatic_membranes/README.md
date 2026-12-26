# Inflation and Deflation

A vacuum pump draws a sheet around a metal part. A needle dents and tears an inflated balloon. A sealed cushion catches a falling weight. The gas pressure in each scene depends on the volume enclosed by the moving mesh.

| [Vacuum Packing](../media/pneumatic_membranes/pack.mp4) | [Needle Puncture](../media/pneumatic_membranes/balloon.mp4) | [Air Cushion](../media/pneumatic_membranes/cushion.mp4) |
| --- | --- | --- |
| ![Vacuum Packing](../media/pneumatic_membranes/pack.jpg) | ![Needle Puncture](../media/pneumatic_membranes/balloon.jpg) | ![Air Cushion](../media/pneumatic_membranes/cushion.jpg) |

## Run

From the repository root, follow [installation](../INSTALL.md). The full pipeline needs an NVIDIA GPU with CUDA and OptiX, Blender 4.2 with Cycles, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if Blender is outside PATH. All geometry and materials are procedural.

```bash
python -m pip install -r pneumatic_membranes/requirements.txt
python -m physstudio run pneumatic_membranes pack --gpu 0
python -m physstudio run pneumatic_membranes balloon --gpu 0
python -m physstudio run pneumatic_membranes cushion --gpu 0
```

For a short render, choose a new output directory. The solver and state checks still run over the full recording.

```bash
python -m pneumatic_membranes.harness --scene pack --gpu 0 --frames 12 --width 512 --output "$PWD/outputs/pneumatic_membranes_preview"
```

The default movie contains 144 frames at 24 fps and 1080 × 1080 pixels. The output folder holds `<scene>.mp4`, `inspection.json` and a `<scene>/` subdirectory. That subdirectory contains the selected scripts in `source/`, a single `states.npz` archive, `metrics.json`, render settings and numbered PNGs in `frames/`.

## Revisions and checks

Pack and cushion share a chamber solver and renderer. Balloon uses the dedicated needle solver, renderer and audit. To reproduce the no-needle control, prefix the balloon command with `NO_PIN=1` and choose a separate output with `--output`.

The [presets](presets.json) map each scene to its scripts. The harness copies these files into the output under their original names, so local imports and source hashes stay consistent. To check the included metrics using only Python and NumPy, run `python -m pneumatic_membranes.audit_reference`. See [model details](METHOD.md), [validation](VALIDATION.md) and [software references](references/sources.json).

# Baking and Cooking

Bread rises along scored edges, a cookie spreads as its surface dries, and bubbles open in a pancake. Each film compresses a different heating interval into six seconds.

| [Bread rise](../media/baking/bread.mp4) | [Cookie spread](../media/baking/cookie.mp4) | [Pancake bubbles](../media/baking/pancake.mp4) |
| --- | --- | --- |
| ![Bread rise](../media/baking/bread.jpg) | ![Cookie spread](../media/baking/cookie.jpg) | ![Pancake bubbles](../media/baking/pancake.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r baking/requirements.txt
python -m physstudio run baking bread --gpu 0
python -m physstudio run baking cookie --gpu 0
python -m physstudio run baking pancake --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m baking.harness --scene bread --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/baking_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. Allow about 1.1 GB per scene for the simulation cache alone. The solver writes `reference.npz`, a numbered NPZ for each sample and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus a JSON record of the render settings.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

# Suction Cups

A vacuum carriage carries a glass pane, a puller lifts a hinged display and a leaking hook drops a load. Each recording includes comparisons with a permanently vented cup and 30 leakage rates.

| [Glass handling](../media/vacuum_suction/glass.mp4) | [Screen lift](../media/vacuum_suction/repair.mp4) | [Loaded hook](../media/vacuum_suction/hook.mp4) |
| --- | --- | --- |
| ![Glass handling](../media/vacuum_suction/glass.jpg) | ![Screen lift](../media/vacuum_suction/repair.jpg) | ![Loaded hook](../media/vacuum_suction/hook.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r vacuum_suction/requirements.txt
python -m physstudio run vacuum_suction glass --gpu 0
python -m physstudio run vacuum_suction repair --gpu 0
python -m physstudio run vacuum_suction hook --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m vacuum_suction.harness --scene glass --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/vacuum_suction_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. The solver writes `states.npz` and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus a JSON record of the render settings.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

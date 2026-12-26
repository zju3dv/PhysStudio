# Elastic Fitting

A phone case, a silicone ear tip and a rubber seal each stretch over a rigid edge. The simulations track how much the opening expands and how far it contracts once seated.

| [Phone case](../media/elastic_fitting/casefit.mp4) | [Ear tip](../media/elastic_fitting/earbud.mp4) | [O-ring](../media/elastic_fitting/oring.mp4) |
| --- | --- | --- |
| ![Phone case](../media/elastic_fitting/casefit.jpg) | ![Ear tip](../media/elastic_fitting/earbud.jpg) | ![O-ring](../media/elastic_fitting/oring.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r elastic_fitting/requirements.txt
python -m physstudio run elastic_fitting casefit --gpu 0
python -m physstudio run elastic_fitting earbud --gpu 0
python -m physstudio run elastic_fitting oring --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m elastic_fitting.harness --scene casefit --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/elastic_fitting_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. The solver writes `state.npz` and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus `render_meta.json`.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

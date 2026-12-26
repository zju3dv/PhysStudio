# Cables and Connectors

A guided carriage seats a braided USB-C plug, tests the catch on an Ethernet plug and folds a locking bar over a flat flex cable. Each run includes a second trajectory with a retention mechanism disabled.

| [USB-C insertion](../media/cables_connectors/usbc.mp4) | [Ethernet latch](../media/cables_connectors/ethernet.mp4) | [Flat flex cable](../media/cables_connectors/ribbon.mp4) |
| --- | --- | --- |
| ![USB-C insertion](../media/cables_connectors/usbc.jpg) | ![Ethernet latch](../media/cables_connectors/ethernet.jpg) | ![Flat flex cable](../media/cables_connectors/ribbon.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r cables_connectors/requirements.txt
python -m physstudio run cables_connectors usbc --gpu 0
python -m physstudio run cables_connectors ethernet --gpu 0
python -m physstudio run cables_connectors ribbon --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m cables_connectors.harness --scene usbc --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/cables_connectors_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. The solver writes `state.npz` and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus `render_meta.json`.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

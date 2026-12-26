# Boxes and Packaging

Watch a die fold a blank into a box, a lid tongue catch in a slot and a tape strip release a pair of spring-loaded flaps. The paired runs isolate crease memory, latch retention and adhesion.

| [Folding a carton](../media/boxes_packaging/carton.mp4) | [Pizza box latch](../media/boxes_packaging/pizza.mp4) | [Tape removal](../media/boxes_packaging/unbox.mp4) |
| --- | --- | --- |
| ![Folding a carton](../media/boxes_packaging/carton.jpg) | ![Pizza box latch](../media/boxes_packaging/pizza.jpg) | ![Tape removal](../media/boxes_packaging/unbox.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r boxes_packaging/requirements.txt
python -m physstudio run boxes_packaging carton --gpu 0
python -m physstudio run boxes_packaging pizza --gpu 0
python -m physstudio run boxes_packaging unbox --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m boxes_packaging.harness --scene carton --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/boxes_packaging_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. The solver writes `state.npz` and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus `render_meta.json`.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

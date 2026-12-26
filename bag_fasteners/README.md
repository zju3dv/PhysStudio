# Bags and Fasteners

A roller closes a press seal, a slider separates and re-engages zipper teeth, and a gripper tears a scored bag. The first two studies show reversible engagement. The last tracks damage that persists after unloading.

| [Press seal](../media/bag_fasteners/ziplock.mp4) | [Zipper slider](../media/bag_fasteners/zipper.mp4) | [Scored bag](../media/bag_fasteners/snack.mp4) |
| --- | --- | --- |
| ![Press seal](../media/bag_fasteners/ziplock.jpg) | ![Zipper slider](../media/bag_fasteners/zipper.jpg) | ![Scored bag](../media/bag_fasteners/snack.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r bag_fasteners/requirements.txt
python -m physstudio run bag_fasteners ziplock --gpu 0
python -m physstudio run bag_fasteners zipper --gpu 0
python -m physstudio run bag_fasteners snack --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m bag_fasteners.harness --scene ziplock --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/bag_fasteners_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. The solver writes `state.npz` and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus `render_meta.json`.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

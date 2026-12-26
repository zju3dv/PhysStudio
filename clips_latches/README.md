# Clips and Latches

A cable stretches the jaws of a desk clip, a pair of buckle arms slide past a shoulder and a battery cover snaps shut. Each fixture applies a reverse load to test retention.

| [Cable clip](../media/clips_latches/cableclip.mp4) | [Side-release buckle](../media/clips_latches/buckle.mp4) | [Battery cover](../media/clips_latches/battery.mp4) |
| --- | --- | --- |
| ![Cable clip](../media/clips_latches/cableclip.jpg) | ![Side-release buckle](../media/clips_latches/buckle.jpg) | ![Battery cover](../media/clips_latches/battery.jpg) |

## Run

Follow the [installation guide](../INSTALL.md) from the repository root. Use a CUDA GPU with NVIDIA Warp 1.6.2, Blender 4.2.9 with Cycles OptiX, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` if the Blender executable is outside PATH. These scripts require GPU execution.

```bash
python -m pip install -r clips_latches/requirements.txt
python -m physstudio run clips_latches cableclip --gpu 0
python -m physstudio run clips_latches buckle --gpu 0
python -m physstudio run clips_latches battery --gpu 0
```

For a short preview, choose an output directory that does not exist yet.

```bash
python -m clips_latches.harness --scene cableclip --gpu 0 --frames 1 --width 512 --output "$PWD/outputs/clips_latches_preview"
```

The harness solves and checks all 144 samples before rendering the requested prefix. Each full film lasts six seconds at 24 fps and uses 1080 × 1080 images. The [presets](presets.json) specify the script paths and Cycles sample limits. The solver writes `state.npz` and `metrics.json`. Blender reads the cached trajectory, generates geometry and materials procedurally, and writes numbered PNGs plus `render_meta.json`.

See the [method and assumptions](METHOD.md), [reference measurements and checks](VALIDATION.md) and [software references](references/sources.json).

## Output files

The output root contains the silent H.264 movie `<scene>.mp4` and an FFprobe report in `inspection.json`. The `<scene>/` subdirectory holds the simulation cache, numerical report, render settings and `frames/0000.png` onward. The encoder uses libx264 at CRF 21 with the slow preset and fast start. The harness verifies the frame count, dimensions, rate, codec and pixel format, then decodes the full stream.

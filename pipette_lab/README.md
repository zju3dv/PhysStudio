# Pipette Lab

The first scene couples a flexible bulb to the pressure and flow in a tapered tube. The second follows four independently metered channels. The last magnifies two liquid bridges as they break and the deposits merge on glass.

| [Transfer pipette](../media/pipette_lab/transfer.mp4) | [Four-channel dispensing](../media/pipette_lab/wells.mp4) | [Liquid bridges](../media/pipette_lab/bridge.mp4) |
| --- | --- | --- |
| ![Squeeze and transfer](../media/pipette_lab/transfer.jpg) | ![Dosing into wells](../media/pipette_lab/wells.jpg) | ![Deposits on glass](../media/pipette_lab/bridge.jpg) |

## Run

From the repository root, follow [installation](../INSTALL.md). Use Blender 4.2 with Cycles and OptiX, an NVIDIA CUDA device, and FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` to the Blender executable if it is outside PATH. For a local CPU test, set `PHYSSTUDIO_CPU=1` before running the harness.

```bash
python -m pip install -r pipette_lab/requirements.txt
python -m physstudio run pipette_lab transfer --gpu 0
python -m physstudio run pipette_lab wells --gpu 0
python -m physstudio run pipette_lab bridge --gpu 0
```

For a short render, choose a new output directory. This example includes both pinch-offs and the start of coalescence. Frame numbering starts at zero.

```bash
python -m pipette_lab.harness --scene bridge --gpu 0 --frames 150 --width 512 --output "$PWD/outputs/bridge150"
```

The harness solves and checks the full trajectory before rendering the requested frames from the beginning. It writes `<scene>.mp4`, `inspection.json` and a `<scene>/` directory containing states and a `frames/` folder. The default films are silent, square and 1080 pixels wide. Transfer plays 240 frames at 30 fps, slowing 60 Hz samples by a factor of two. Wells and bridge play 192 frames at 24 fps, slowing 120 Hz samples by a factor of five.

All geometry, materials and camera motion are procedural. These reduced models illustrate flow and deformation under prescribed actuation. See [model details](METHOD.md), [validation](VALIDATION.md) and [software references](references/sources.json).

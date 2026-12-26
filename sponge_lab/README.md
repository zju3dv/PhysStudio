# Sponge Lab

A gripper sweeps up a spill and squeezes the pad over a beaker. A platen compresses a second pad in a bath and lifts it as it recovers. A third pad passes through a roller gap and drains into a tray.

| [Spill recovery](../media/sponge_lab/sponge.mp4) | [Soaking and recovery](../media/sponge_lab/soak.mp4) | [Twin rollers](../media/sponge_lab/roller.mp4) |
| --- | --- | --- |
| ![Water entering a beaker](../media/sponge_lab/sponge.jpg) | ![Pad in a glass tank](../media/sponge_lab/soak.jpg) | ![Water running off a roller](../media/sponge_lab/roller.jpg) |

## Run

From the repository root, follow [installation](../INSTALL.md). Use Blender 4.2 with Cycles and OptiX, an NVIDIA CUDA device, a C++14 compiler, FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` to the Blender executable if it is outside PATH. The compiler defaults to `c++`. Set `CXX` to choose another compatible executable. For a local CPU test, set `PHYSSTUDIO_CPU=1` before running the harness.

```bash
python -m pip install -r sponge_lab/requirements.txt
python -m physstudio run sponge_lab sponge --gpu 0
python -m physstudio run sponge_lab soak --gpu 0
python -m physstudio run sponge_lab roller --gpu 0
```

For a shorter render, choose a new output directory. This example includes compression and the peak liquid uptake.

```bash
python -m sponge_lab.harness --scene soak --gpu 0 --frames 140 --width 512 --output "$PWD/outputs/soak140"
```

The harness builds the liquid mesher, solves and checks the full trajectory, then renders the requested frames from the beginning. It saves `<scene>.mp4`, `inspection.json`, `frames/` and a `<scene>/` directory with the state and water balance. All films run at 24 fps without audio and default to a square 1080-pixel image. Spill recovery lasts nine seconds (216 frames). The bath and rollers each last eight seconds (192 frames).

All assets are procedural. Prescribed motion drives reduced models of compression, storage and drainage. See [model details](METHOD.md), [validation](VALIDATION.md) and [software references](references/sources.json).

# Cube manipulation

How much of a quarter turn comes from fingertip traction, and how much comes from the cube's detent? These three demonstrations follow a 3 × 3 cube through a known sequence of moves. The first two use pairs of fingers on fixed Sharpa Wave hands. The third uses opposing rotary chucks. All three record the contact torque and the resulting layer angle.

| [One hand](../media/cube_manipulation/solo.mp4) | [Two hands](../media/cube_manipulation/duo.mp4) | [Six-axis machine](../media/cube_manipulation/robot.mp4) |
| --- | --- | --- |
| ![Two fingers turning one face](../media/cube_manipulation/solo.jpg) | ![Two mounted hands alternating turns](../media/cube_manipulation/duo.jpg) | ![Opposed chucks around the cube](../media/cube_manipulation/robot.jpg) |

| Scene | What moves | Turns |
|---|---|---:|
| `solo` | The right index and middle fingers turn the right face. The little and ring fingers turn the upper face. | 4 |
| `duo` | The two hands alternate. Each uses its index and middle fingers together. | 5 |
| `robot` | A four-pad chuck advances as its opposing chuck braces the cube. Central retainers hold the cube between exchanges. | 9 |

Each sequence reverses a known scramble. The experiment tests how the contacts transmit torque. It omits visual recognition, general solution search and hardware control.

## Run

Follow the [installation guide](../INSTALL.md) and use an NVIDIA GPU with CUDA and Cycles OptiX support. The reference setup uses Blender 4.2.9, Warp 1.6.2 and FFmpeg with libx264 and ffprobe. Put Blender on PATH or set `BLENDER_BIN` to its executable. The package includes the hand geometry and calibration. The harness requires no MuJoCo installation or separate model download.

From the repository root, select a scene and a new output directory.

```sh
python -m pip install -r cube_manipulation/requirements.txt
python -m cube_manipulation.harness --scene solo --gpu 0 --output outputs/cube-solo
python -m cube_manipulation.harness --scene duo --gpu 0 --output outputs/cube-duo
python -m cube_manipulation.harness --scene robot --gpu 0 --output outputs/cube-robot
```

For a shorter preview, render the first 48 frames at 512 pixels square.

```sh
python -m cube_manipulation.harness --scene solo --gpu 0 --frames 48 --width 512 --output outputs/cube-preview
```

The harness always solves and checks the full sequence. The frame and width options affect rendering and encoding. A complete movie contains 144 frames at 24 fps, 1080 pixels square, with no audio. The output directory contains `<scene>.mp4`, `inspection.json` and a `<scene>/` subdirectory with `state.npz`, `metrics.json`, `geometry.json`, render settings and numbered PNGs in `frames/`. Choose a fresh directory for each run.

## Inspect the experiment

The [method](METHOD.md) describes how the solver converts finger motion into layer torque. The [validation report](VALIDATION.md) compares paired strokes with otherwise identical one-contact and zero-friction trials. [Source records](references/sources.json) identify the bundled [Sharpa Wave assets](hands/sharpa_wave/README.md) and their [Apache 2.0 license](hands/sharpa_wave/LICENSE).

# AnisoMPM

[AnisoMPM](https://joshuahwolper.com/anisompm) models how fibers guide a crack through soft materials. Each scene runs a 3D Warp simulation, rebuilds both sides of the tear and renders the moving surfaces in Blender Cycles.

| Demo | Scene | Particles | Recorded frames | Video at 24 fps |
| --- | --- | ---: | --- | ---: |
| [Dongpo Pork](../media/anisompm/pork.mp4) | `pork` | 499,999 | 144–352 | 8.71 s |
| [Beef](../media/anisompm/meat.mp4) | `meat` | 500,000 | 12–131 | 5 s |
| [Orange Slice](../media/anisompm/orange.mp4) | `orange` | 80,000 | 0–119 | 5 s |

## Setup

Run from the repository root on Linux with Python 3.10 and an NVIDIA CUDA GPU.
Install g++ with C++17 and OpenMP, Eigen 3, Python development headers, curl,
FFmpeg with libx264 and ffprobe, and Blender 4.2.9 with Cycles. The defaults
are `g++`, `/usr/include/eigen3` and `blender` on PATH. Override them with
`CXX`, `EIGEN3_INCLUDE_DIR` and `BLENDER` as needed.

```bash
python -m pip install -r anisompm/requirements.txt
python -m physstudio fetch anisompm
```

The downloader verifies the [authors' archive](https://github.com/penn-graphics-research/ziran2020#unzip-data)
and saves two meshes under `data/anisompm/`. Set `PHYSSTUDIO_DATA_ROOT` to
move the data directory. For offline installation use
`python -m anisompm.fetch --archive /path/to/Data.zip`.
Orange Slice generates its inputs locally and can skip the download.

## Record a scene

```bash
python -m physstudio run anisompm pork --gpu 0
python -m physstudio run anisompm meat --gpu 0
python -m physstudio run anisompm orange --gpu 0
```

Each run needs a fresh output directory and several GB of free space.
The default path is `outputs/anisompm/<scene>/`. Open
`videos/main/index.html` there or play `videos/main/<scene>.mp4` directly.
The default render is 1920 × 1080. The repository gallery uses smaller
1280 × 720 copies. To record all three in one output in table order, run
`python -m anisompm.harness --output outputs/food --gpu 0`.

A short run keeps the particle count, substeps and settling interval.
It stops after the first N frames of the shot. For pork the six seconds
before the lift still run. A short clip can end before visible fracture.
Choose a width divisible by 32 and at least 64 pixels.

```bash
python -m physstudio run anisompm orange --gpu 0 --frames 4 --width 320 --output outputs/orange_test
```

## Resume and replay

The harness runs `prepare`, `simulate`, `surface`, `render` and `encode`.
Use `--stage` to run one stage at a time. To continue an interrupted
four-frame test, keep the same preset, asset files, code and frame count.
Omit `--frames 4` for a full recording.

```bash
python -m anisompm.harness --scene orange --output outputs/orange_test --stage simulate --resume --frames 4 --gpu 0
python -m anisompm.harness --scene orange --output outputs/orange_test --stage surface
python -m anisompm.harness --scene orange --output outputs/orange_test --stage render --gpu 0 --width 320
python -m anisompm.harness --scene orange --output outputs/orange_test --stage encode
```

Simulation stores particle samples, full-precision checkpoints and diagnostics
in `replay/<scene>/`. Surface reconstruction uses the recorded edge history
and writes `mesh/main/<scene>/`. Render a new take from these meshes without
repeating the solver. This example selects three zero-based shot indices
from a full Beef run, fills the remaining frames and encodes the take.

```bash
python -m anisompm.harness --scene meat --output outputs/anisompm/meat --stage render --take review --indices 0 66 119 --width 960 --samples 32 --gpu 0
python -m anisompm.harness --scene meat --output outputs/anisompm/meat --stage render --take review --gpu 0
python -m anisompm.harness --scene meat --output outputs/anisompm/meat --stage encode --take review
```

Use `--start 0 --stride 2` and `--start 1 --stride 2` on separate GPUs
for even and odd frames. Use identical settings and a shared take directory.
The renderer skips completed PNGs in `renders/<take>/<scene>/`.
Cycles defaults to OptiX. The render stage also accepts `--engine CUDA` or
`--engine CPU`. Simulation always uses CUDA.

[Method](METHOD.md) · [Validation](VALIDATION.md) · [References](references/sources.json) · [Asset hashes](references/assets.json)

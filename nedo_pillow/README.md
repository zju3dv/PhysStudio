# NeDO Pillow Dressing

A few points on the open hem pull a sewn cover over a rigid core. Watch the released edges relax on the first two pillows and the gathered end stay closed on the bolster.

| [Bed pillow](../media/nedo_pillow/sleeve.mp4) | [Square cushion](../media/nedo_pillow/cushion.mp4) | [Round bolster](../media/nedo_pillow/bolster.mp4) |
| --- | --- | --- |
| ![Bed pillow](../media/nedo_pillow/sleeve.jpg) | ![Square cushion](../media/nedo_pillow/cushion.jpg) | ![Round bolster](../media/nedo_pillow/bolster.jpg) |

## Setup

Follow the [PhysStudio installation guide](../INSTALL.md). Obtain the Standalone
implementation and checkpoint from the [NeDO authors](https://zhoujingyu.com/nedo/).
This directory includes the scene code only. NeDO and its weights remain under
their own terms. Use Linux with an NVIDIA CUDA GPU. Create the separate NeDO
environment using its upstream `environment.yml`. Keep its Warp and PyTorch
versions isolated from PhysStudio. The scenes generate their own meshes and
require no example dataset.

From the PhysStudio root, replace these paths with the locations on your machine.
The checkout must contain `nedo/solver/solver.py`, `config.yaml` and
`checkpoints/2026-12-05.pt`. [Reference hashes](references/sources.json)
identify the solver file and weights used for the films.

```bash
export NEDO_ROOT="$HOME/src/nedo"
export NEDO_PYTHON="$HOME/miniconda3/envs/nedo/bin/python"
export BLENDER_BIN="$(command -v blender)"
python -m pip install -r nedo_pillow/requirements.txt
```

The launcher uses the current interpreter if `NEDO_PYTHON` is unset. Use Blender
4.2 or later with Cycles OptiX and FFmpeg with libx264 on PATH. Setting
`PILLOW_CPU=1` selects CPU rendering. Simulation always needs CUDA. Set
`NEDO_GRAPH=0` for eager execution on drivers without conditional CUDA graphs.

## Run

```bash
python -m physstudio run nedo_pillow sleeve --gpu 0
python -m physstudio run nedo_pillow cushion --gpu 0
python -m physstudio run nedo_pillow bolster --gpu 0
```

Each run saves a silent 1080 × 1080 movie at 24 fps in
`outputs/nedo_pillow/<scene>/<scene>.mp4`. Choose a fresh directory for each run.
Use `--dry-run` to inspect the command without installing NeDO. Use
`--frames 12 --width 256` for a short opening sequence. This keeps the simulation time step
and truncates the action.

## Inspect a simulation before rendering

```bash
OUT="$PWD/outputs/nedo_pillow-check"
python -m nedo_pillow.harness --scene sleeve --output "$OUT" --gpu 0 --stage simulate
python -m nedo_pillow.harness --scene sleeve --output "$OUT" --stage validate
python -m nedo_pillow.harness --scene sleeve --output "$OUT" --stage render
python -m nedo_pillow.harness --scene sleeve --output "$OUT" --stage encode
```

`states.npz` stores cloth and collider samples, rest geometry, topology, timing
and constraints. `metrics.json` records the parameters, checkpoint hash, energy
samples and diagnostics. `traces.json` holds per-frame measurements.
The renderer reads these saved positions and writes `frames/0000.png` onward.
See the [model](METHOD.md), [presets](presets.json) and [checks](VALIDATION.md).

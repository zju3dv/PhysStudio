# Power Plastics

[Qu et al.](https://doi.org/10.1145/3618344) describe how to simulate
foam as a deformable material while tracking the volume of each bubble.
This independent Warp implementation reconstructs the shared films,
traces light through them with OptiX, and renders three six-second shots.

[Video gallery](../media/index.html#power-plastics) · [Method](METHOD.md) ·
[Validation](VALIDATION.md) · [References](references/sources.json)

| Scene | Preset | Final active sites | Simulated time |
| --- | --- | ---: | ---: |
| Bubble Letters | `letters` | 8,776 | 1.584 s |
| Water and Foam | `flush` | 23,167 foam and 164,781 water | 3.456 s |
| Dropping Bubbles | `palm` | 5,030 | 0.288 s |

## Install

Run from the repository root in the [shared environment](../INSTALL.md).
The scenes use procedural geometry. Simulation requires an NVIDIA CUDA GPU
and Warp 1.6.2. Mesh extraction uses a C++17 compiler and OpenMP. For
rendering, install PyMCubes, a CUDA toolkit with nvcc, the OptiX 7.7 headers
and an NVIDIA driver with OptiX support. Encoding uses FFmpeg with libx264
and ffprobe.

```bash
python -m pip install -r power_plastics/requirements.txt
git clone --depth 1 --branch v7.7.0 https://github.com/NVIDIA/optix-dev.git .cache/optix-dev
export OPTIX_ROOT="$PWD/.cache/optix-dev"
export CUDA_HOME=/usr/local/cuda-12.1
```

Adjust `CUDA_HOME` to the toolkit directory or leave it unset to find
`nvcc` on PATH. If you have an OptiX 7.7 installation, point `OPTIX_ROOT`
at the directory containing `include/optix.h` and skip the clone. The tested
system uses Linux and a 24 GB RTX 3090. Set `POWER_PLASTICS_ARCH` to
the CUDA virtual architecture for your GPU when needed (default
`compute_86`). Native modules compile on first use. Set
`POWER_PLASTICS_CACHE` to move the build cache from `.cache/power_plastics`.

## Run

```bash
python -m physstudio run power_plastics letters --gpu 0
python -m physstudio run power_plastics flush --gpu 0
python -m physstudio run power_plastics palm --gpu 0
```

Each job uses a fresh `outputs/power_plastics/<scene>/` directory.
The full job saves 144 simulation states, reconstructs each surface and
renders at 1920 × 1080. The MP4 plays at 24 fps. Allow at least 20 GB of
free storage for the complete bowl run, which retains both liquid and
foam meshes. The gallery uses smaller 1280 × 720 encodes of the same shots.

```bash
python -m physstudio run power_plastics letters --frames 3 --width 320 \
  --gpu 0 --output outputs/foam_check
python -m physstudio run power_plastics flush --dry-run
```

`--frames` selects the first 1–144 samples on the original timeline.
Particle spacing, the full injection schedule, timestep, solver settings
and camera timing stay fixed. Sample zero follows the first 11, 12 or 2
substeps respectively. A short prefix may end before contact. Use a
width divisible by 32 for even 16:9 frames.

## Stages and replay

The same harness can simulate without rendering, continue a recording
and render after the simulation finishes. Use the same output directory
and scene in all commands for one recording.

```bash
out=outputs/palm_stages
python -m power_plastics.harness --scene palm --stage simulate --gpu 0 --frames 2 --output "$out"
python -m power_plastics.harness --scene palm --stage simulate --gpu 0 --frames 3 --resume --output "$out"
python -m power_plastics.harness --scene palm --stage validate --output "$out"
python -m power_plastics.harness --scene palm --stage surface --workers 4 --output "$out"
python -m power_plastics.harness --scene palm --stage render --gpu 0 --width 640 --output "$out"
python -m power_plastics.harness --scene palm --stage encode --output "$out"
```

Extend a simulation before starting the surface stage. A resumed simulation
checks the saved source fingerprints, initial arrays and frame sequence.
Re-running `surface` reuses matching geometry and rechecks the saved files.
For another image size or sample count, use a distinct `--take`. The
following renders the first frame and then resumes the rest.

```bash
python -m power_plastics.harness --scene palm --stage render --output "$out" \
  --gpu 0 --width 320 --samples 8 --take preview --end 1
python -m power_plastics.harness --scene palm --stage render --output "$out" \
  --gpu 0 --width 320 --samples 8 --take preview --start 1 --resume
python -m power_plastics.harness --scene palm --stage encode --output "$out" --take preview
```

`--end` is exclusive. Resume requires the same render settings. A separate
take writes `palm_preview.mp4` in this example.

| Output | Contents |
| --- | --- |
| `simulation/` | Initial sites, configuration, state arrays and per-step diagnostics |
| `audit.json` | State hashes and transport and determinant checks |
| `foam/`, `water/`, `surfaces.json` | Shared films, optional liquid geometry and mesh checks |
| `render/` | PNG frames before the fixed shot curve, render settings and hashes |
| `<scene>.mp4`, `<scene>.jpg`, `<scene>.json` | Encoded video, poster and stream verification |

The gallery scenes use custom material settings and geometry. The solver
preserves bubble identities and omits rupture. See [the model notes](METHOD.md)
for the differences from the paper and the scope of the checks.

# Black Holes

Follow light from a rotating disk, a distant spiral galaxy and two orbiting black holes.
A CUDA ray tracer integrates the curved light paths in three dimensions. Warp
transports the emission pattern around each disk.

| Scene | Film | Frames | What to watch |
| --- | --- | ---: | --- |
| `corona` | The Last Orbit | 216 | As the camera descends, the back of the disk appears above the shadow. |
| `caustic` | Einstein Crossing | 192 | Two images of the galaxy stretch into a ring at frame 96 and trade sides. |
| `binary` | Mutual Eclipse | 288 | The blue disk moves in front of the gold disk and bends its image into multiple arcs. |

The first two shots use Schwarzschild optics. The binary follows a Newtonian
orbit with an approximate two-centre optical field frozen during each ray.
The disks have circular motion and prescribed emissivity. The model omits
gas inflow, magnetic turbulence, spin and merger dynamics.

[Optics and emission](METHOD.md) · [Numerical checks](VALIDATION.md) ·
[References](references/sources.json)

## Run one shot

Follow the [CUDA installation guide](../INSTALL.md#black-holes).
You need a Linux NVIDIA GPU environment with a CUDA-enabled PyTorch build,
the CUDA toolkit with `nvcc`, a compatible C++17 compiler, Warp and FFmpeg
with libx264 and ffprobe. All imagery is procedural.

```bash
python -m physstudio run black_holes corona --gpu 0
python -m physstudio run black_holes caustic --gpu 0
python -m physstudio run black_holes binary --gpu 0
```

Each run writes `outputs/black_holes/<scene>/videos/main/<scene>.mp4`
and an offline `index.html`. The default is 1920 × 1080 at 24 fps.
Gallery encodings use 1280 × 720. For a short pipeline test, use a fresh output.

```bash
python -m physstudio run black_holes corona --gpu 0 --frames 5 --width 320 --output outputs/orbit_test
```

Add `--dry-run` to inspect the command. A short run saves the full orbit and
renders only the first requested frames, preserving each exposure and the
integration step. The width must be divisible by 32 and at least 64. The
first run generates the 4096 × 2048 star field and 1536 × 1536 galaxy under
`data/black_holes/`. Set `PHYSSTUDIO_DATA_ROOT` to relocate this shared cache.
The renderer compiles the CUDA tracer in the run's `build/` directory.

## Replay, resume and inspect

For all three films, the 29-second reel and a local player in one directory, run

```bash
python -m black_holes.harness --output outputs/lensing --gpu 0
```

Use `--scene` with one or more preset names to select and order the shots.
The harness stores the trajectories, initial disk maps, configuration and
source hashes under `states/<scene>/`. It evaluates the circular transport
directly from these initial conditions at any frame. The following staged
commands generate a new run and inspect the moment of alignment.

```bash
run=outputs/ring
python -m black_holes.harness --output "$run" --stage simulate --scene caustic
python -m black_holes.harness --output "$run" --stage render --scene caustic --gpu 0 --indices 0 96 191
python -m black_holes.harness --output "$run" --stage render --scene caustic --gpu 0
python -m black_holes.harness --output "$run" --stage encode --scene caustic
```

The first render writes three JPEGs to `films/main/caustic/`. The second fills
in the gaps using the same settings. The encoder reads the frame count and
resolution from the saved take and verifies the complete recording. For a
short run, repeat the original `--frames` and `--width` when resuming the
render stage. Choose a new `--take` for changes to rendering settings and
keep the same take name for encoding. Use a fresh output for new trajectories.

| Render option | Default | Meaning |
| --- | ---: | --- |
| `--ss` | 4 | Samples per axis, giving 16 rays per pixel |
| `--shutter` | 0.38 | Exposure in frame intervals, from 0 to 1 |
| `--step` | 0.115 | Ray step as a fraction of the nearest lens distance, from 0.06 to 0.16 |
| `--start`, `--stride` | 0, 1 | First frame index and spacing for disjoint render jobs |

For multiple GPUs, run `--stage simulate` once and optionally precompute
the backgrounds with `--stage maps`. Launch a render per device with the
same `--stride N` and distinct starts from 0 through N−1. Encode only after
all shards finish. Keep the same scene list for the stages.

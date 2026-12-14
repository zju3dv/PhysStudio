# Smoke Splats

A Warp solver advances smoke from rest. Persistent 3D Gaussians follow the
flow, and gsplat projects them into a moving camera. The three scenes draw on
[LagrangianSplats](https://taoningxiao.github.io/lagrangiansplats/).
They run without video inputs, training or checkpoints.

| Scene | Source and interaction | Final Gaussian count |
| --- | --- | ---: |
| `suzanne` | A single buoyant puff flows around a closed mesh | 2,162,532 |
| `sphere` | A continuous warm plume splits around a sphere | 2,400,840 |
| `biplume` | Two opposing colored jets roll into a sheet | 4,020,552 |

## Run

Follow the [CUDA setup](../INSTALL.md) with PyTorch 2.4, Warp 1.6.2, gsplat
1.5.3, FFmpeg with libx264 and ffprobe. The base installation includes
the [Python dependencies](requirements.txt). Only Suzanne needs Blender
4.2 LTS on PATH or `BLENDER` set to the executable. The first run generates
and caches [the mesh](../ASSETS.md) locally.

From the repository root, start with four movie frames at reduced image size.

```bash
python -m physstudio run smoke_splats biplume --gpu 0 --frames 4 --width 320 --output outputs/smoke_test
```

Run each full movie in its own fresh directory.

```bash
python -m physstudio run smoke_splats suzanne --gpu 0
python -m physstudio run smoke_splats sphere --gpu 0
python -m physstudio run smoke_splats biplume --gpu 0
```

The default movie path is `outputs/smoke_splats/<scene>/videos/main/<scene>.mp4`.
Use `--output` to replace the run directory and `--dry-run` to print the
command. Full runs store about 5.6, 3.1 and 6.4 GiB of particle states,
respectively, plus velocity fields and rendered images.

Each movie covers states 12–227 at 30 fps, 960 × 1080. Use `--frames 2` through
`--frames 216` for a prefix with the same warm-up, grid, time step, particle
rate and camera timing. Choose a width divisible by 16 for an 8:9 movie.
A short run can end before the smoke reaches the obstacle.

## Record and replay

The harness separates the simulation from rendering and encoding. This example
records a short Sphere run, previews two frames, fills in the rest and encodes it.

```bash
run=outputs/smoke_replay
python -m smoke_splats.harness --scene sphere --output "$run" --gpu 0 --stage simulate --frames 12
python -m smoke_splats.harness --scene sphere --output "$run" --gpu 0 --stage render --width 640 --indices 0 11
python -m smoke_splats.harness --scene sphere --output "$run" --gpu 0 --stage render
python -m smoke_splats.harness --scene sphere --output "$run" --stage encode
```

- `replay/<scene>/` contains the settings, flow diagnostics, saved centers,
  solid geometry where applicable and a completion record. Start a new run
  if simulation stops before completion.
- Movie indices start at zero. Rendering skips finished images under
  `replay/<scene>/renders/main/` and reuses the recorded width. To change
  resolution, choose a new `--take` for both render and encode.
- To split rendering across two GPUs, run the render command twice with
  `--gpu 0 --start 0 --stride 2` and `--gpu 1 --start 1 --stride 2`.
  Use the same width and take. Encode once both workers finish.
- `--stage verify` optionally checks saved fields and trajectories and writes
  `replay/<scene>/verified.json`. Encoding writes a movie and JSON report
  under `videos/<take>/`.

[Method](METHOD.md) · [Presets](presets.json) · [Validation](VALIDATION.md) · [References](references/sources.json)

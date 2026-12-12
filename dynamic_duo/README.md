# Dynamic Duo

[Li et al.](https://doi.org/10.1145/3641519.3657449) couple implicit
solid contact to explicit material points. These three studies use Warp
for MPM, C++ and Eigen for contact, CUDA for the shell linear solve, and
Blender Cycles for rendering.

| Preset | Motion | Simulation | Film at 24 fps |
| --- | --- | ---: | ---: |
| `honey` | An amber ribbon folds on chintz. Three strips compare friction values of 1.1, 0.44 and 0.045. | 1.40 s per strip | 2 × 144 frames, 12 s |
| `sand` | A perforated cloth lifts a column of colored sand and releases one corner. | 2.16 s | 144 frames, 6 s |
| `boat` | A free propeller drives a bronze hull. The motor winds down and the boat coasts. | 1.912 s | 240 frames, 10 s |

[Method and choices](METHOD.md) · [Numerical checks](VALIDATION.md) ·
[Research references](references/sources.json)

## Run from the repository root

Follow the [installation guide](../INSTALL.md#dynamic-duo). The three cases
generate their own meshes, particles and cloth prints. Use a CUDA GPU and
keep the system C++17 compiler, Eigen headers and nvcc available. The
first run builds native code in `.cache/dynamic_duo`. Set `DUO_CACHE` to
change that location. The harness detects the GPU architecture unless
`DUO_ARCH` is set. For rendering, put Blender 4.0.2 on PATH or set
`BLENDER` to its executable. Use a build with OptiX support.

```bash
python -m physstudio run dynamic_duo honey --gpu 0
python -m physstudio run dynamic_duo sand --gpu 0
python -m physstudio run dynamic_duo boat --gpu 0
```

Each command creates `outputs/dynamic_duo/<scene>/`. The finished video is
`films/main/<scene>.mp4` under that directory. The default is 1920 × 1080.
The gallery uses compact 1280 × 720 copies. Check free disk space before a
full simulation. Large runs retain particle states, surfaces and every
rendered frame, which can take tens of gigabytes.

For a short test use a fresh directory. The following runs the first three
samples of each honey shot, producing six video frames. The first shot
follows the middle trial. The three-strip comparison replays the same time
interval with all three coefficients.

```bash
python -m physstudio run dynamic_duo honey --gpu 0 --frames 3 --width 320 --output outputs/duo_short
```

Use 2–144 frames per shot for honey or sand and 2–240 for the boat.
Short recordings retain the spatial resolution, timestep, source schedule
and camera timing of the full preset. Early frames may precede contact.
Choose a width divisible by 32 for even 16:9 dimensions. Add `--dry-run`
to inspect the launcher command.

## Stages and replay

The harness runs `simulate`, `cache`, `validate`, `render` and `encode` in
order. To work one stage at a time, select each stage on the same run.
Here is a short example.

```bash
run=outputs/duo_staged
python -m dynamic_duo.harness --scene boat --gpu 0 --output "$run" --stage simulate --frames 12
for stage in cache validate render encode; do
  python -m dynamic_duo.harness --scene boat --gpu 0 --output "$run" --stage "$stage" --width 640
done
```

Use a named take for a new camera or resolution. This renders the full-tank
view from an existing boat run and writes `films/tank/boat.mp4`. It reuses
the exact states and water meshes. Use the same options for both stages.

```bash
for stage in render encode; do
  python -m dynamic_duo.harness --scene boat --gpu 0 --output outputs/dynamic_duo/boat \
    --stage "$stage" --take tank --full-tank
done
```

Add `--samples 8` to both commands for a lower Cycles sample limit.
Use a new take when changing render settings. A repeated render skips
completed PNGs. Simulation changes require a new output directory.

## Recovery and records

After checking that the original job has stopped, resume a run with the
same settings and source code. This example continues the default sand run.

```bash
python -m dynamic_duo.harness --scene sand --gpu 0 --output outputs/dynamic_duo/sand --resume
```

A simulation can resume after its first complete sample. Recovery checks
the step and frame logs and source hashes, saves any extra step records,
and reloads the last complete particle, contact and solid states.
The run stores `job.json` and a subdirectory per simulation (`high`,
`mid`, `low`, `sand` or `boat`). Each contains the effective configuration,
a source snapshot, static geometry, step diagnostics and frame archives.
The validation stage creates `validation.json`. The film directory includes
the render settings and a decoded-stream report with the MP4 hash.

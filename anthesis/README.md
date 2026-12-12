# Anthesis

Grow a flower from a leafy bud through full bloom. Water transport drives
changes in petal length and curvature. A Warp solver balances elastic
bending, gravity and crowding between layers. Blender Cycles renders the
resulting 3D surfaces. All geometry, textures and backgrounds are procedural.

| Preset | Flower | Motion |
| --- | --- | --- |
| `lily` | Stargazer Lily | Six tepals curl back in two alternating groups, revealing six anthers. |
| `rose` | Coral Rose | Five sepals peel away as 36 petals unfold in eight layers. |
| `dahlia` | Sunset Dahlia | An opening front moves inward through 169 florets in 15 layers. |

[Method and limitations](METHOD.md) · [Validation](VALIDATION.md) ·
[Research references](references/sources.json)

## Run a flower

Follow the [installation guide](../INSTALL.md#anthesis) and run from the
repository root. No asset download, input image or training is required.
Set `BLENDER` to the Blender 4.0.2 executable if it is outside PATH.

```bash
python -m physstudio run anthesis lily --gpu 0
python -m physstudio run anthesis rose --gpu 0
python -m physstudio run anthesis dahlia --gpu 0
```

Each run writes `outputs/anthesis/<scene>/videos/main/<scene>.mp4` and an
offline player in the same folder. The default film has 168 frames at 24 fps
and 1920 × 1080. The gallery uses compact 1280 × 720 encodings. A quick
CPU preview can run without an NVIDIA GPU.

```bash
python -m physstudio run anthesis lily --gpu cpu --frames 5 --width 320 --output outputs/lily_cpu
```

Choose a fresh output for each simulation. Add `--dry-run` to inspect the
command. With the default 6,144 transport steps, `--frames` accepts 2 to
6,145 samples across the complete growth interval, including both endpoints.
Playback stays at 24 fps. Use a width divisible by 32 and at least 64 pixels.

## Controls and stages

The harness runs all three scenes by default. The following command produces
one film per flower, a 21-second reel and a local player in
`outputs/blooms/videos/main/`.

```bash
python -m anthesis.harness --output outputs/blooms --gpu 0
```

| Option | Default | Effect |
| --- | --- | --- |
| `--scene` | `lily rose dahlia` | Select the plants and reel order. |
| `--water` | 1 | Relative supply in [0, 1]. Zero stops growth while the camera still moves. |
| `--stiffness` | 1 | Relative bending stiffness in [0.4, 10]. Higher values reduce bending under load. |
| `--seed` | Species preset | Nonnegative integer that varies size, spacing, phase and timing. |
| `--steps` | 6144 | Number of transport steps over the full interval. Increase for a finer time step. |
| `--samples` | 20 | Cycles sample budget per pixel. |
| `--take` | `main` | Name for a render and video directory within a run. |

The first two commands below need only the simulation environment. The
remaining stages render and encode a low-supply rose from those saved states.

```bash
run=outputs/rose_limited
python -m anthesis.harness --scene rose --stage simulate --output "$run" \
  --gpu cpu --steps 8192 --frames 12 --water 0.36 --stiffness 1.5 --seed 41
python -m anthesis.harness --scene rose --stage audit --output "$run"
for stage in render encode gallery
do
  python -m anthesis.harness --scene rose --stage "$stage" --output "$run" \
    --gpu cpu --take review --width 640 --samples 4
done
```

The run stores the effective config, source snapshot, `states.npz` and audit
reports under `states/<scene>/`. The renderer generates maps in `materials/`
and saves PNGs under `films/<take>/<scene>/`. The encode and gallery stages
write to `videos/<take>/`. Use the same scene selection for later stages.

To resume a render, repeat the render stage with identical settings.
The renderer checks source, input and map hashes before skipping completed
frames. Use a new take for camera, width or sampling changes. For multiple
GPUs, run `--stage maps` once, then use separate render processes with
`--stride N` and distinct `--start` values from 0 through N−1. Encode after
every shard finishes. A change to the growth model requires a fresh run.

## Optional 3D export

After the three-scene run, export the animation to OpenUSD.

```bash
python -m pip install usd-core==24.8
python -m anthesis.export_usd outputs/blooms/states outputs/blooms/materials outputs/blooms/meshes
```

Use `--case lily` for a single saved flower. Each USDC stores animated
vertices, fixed quads and preview colors, with Z up and units in millimetres.
Time codes start at 1 and advance at 24 fps. Use the film renderer for the
Cycles materials and lighting. Dense petal surfaces can intersect under the
approximate layer constraint. See [the model description](METHOD.md) for details.

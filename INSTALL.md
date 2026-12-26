# Installation

Tested with Linux, Python 3.10, PyTorch 2.4.0, CUDA 11.8, Warp 1.6.2,
gsplat 1.5.3, and an NVIDIA RTX 3090. A CUDA toolkit and a C++ compiler are
needed for gsplat's CUDA extension. Install `ffmpeg`, `ffprobe`, and the DejaVu
Sans fonts on your system.

From this repository:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Set `CUDA_HOME` if the CUDA toolkit is outside the system search path.
The first render compiles the CUDA extension. The demo launcher stores build
caches in `.cache/` and outputs in `outputs/`.

```bash
python -m physstudio fetch bread
python -m physstudio run enlivening bread --gpu 0
```

The methods share Gaussian loading, camera, video, and download helpers;
install them together. Each method has its own simulation code and presets.
Run commands from the repository root. Choose a fresh `--output` for each run.

```bash
# Print the exact commands without running them.
python -m physstudio run snow playground --dry-run
# A short end-to-end run.
python -m physstudio run splashing plunge --frames 2 --width 320 \
  --output outputs/check_plunge --gpu 0
# Store downloaded assets outside the checkout.
export PHYSSTUDIO_DATA_ROOT=/path/to/assets
```

`--frames` controls saved simulation steps for splashing and magnetism, video
frames for rain, snow, lava, storms, lightning, and water–sand, and the approximate half-speed video length for
locomotion (the initial state adds one frame).

For Plant Wilting previews, `--frames` sets both simulation and video frames.

See [VALIDATION.md](VALIDATION.md) for completed checks and validation commands.

Lava scene preparation also uses Node.js 22+ and the pinned PlayCanvas converter; see [LavaGS](lava_gs/README.md).

Water + Sand uses procedural scenes and the same installed dependencies:

```bash
python -m physstudio run water_sand castle --gpu 0
```

Plant Wilting installs its pinned Newton / Warp solver into a project-local directory:

```bash
python -m plant_wilting.runtime
python -m physstudio fetch potted_plant
python -m physstudio run wilting potted_plant --gpu 0
```

Its solver runs in a separate process; the shared rendering environment stays at
Warp 1.6.2. See [Plant Wilting](plant_wilting/README.md) for all three scenes.

StormGS uses the shared environment and the existing scene downloaders:

```bash
python -m physstudio fetch playground
python -m physstudio run storm playground --gpu 0
```

See [StormGS](storm_gs/README.md) for the coastal and desert scenes.

ThunderGS uses the same environment and scene downloaders:

```bash
python -m physstudio fetch firewoods
python -m physstudio run thunder firewoods --gpu 0
```

See [ThunderGS](thunder_gs/README.md) for Zohar, Train, cached discharges, and replay.

Capillary Contact uses NumPy/SciPy for simulation and Blender 4.2.9 for rendering:

```bash
python -m pip install -r surface_tension/requirements.txt
export BLENDER=/path/to/blender
python -m physstudio run capillary paperclips --gpu 0
```

See [Capillary Contact](surface_tension/README.md) for the orchard assets,
CPU rendering, and all three presets. `--frames` controls both saved states and video frames.

Ice Melting uses Warp 1.6.2 and trimesh for simulation and Blender 4.2.9 for rendering:

```bash
python -m pip install -r ice_melting/requirements.txt
export BLENDER=/path/to/blender
python -m physstudio run ice cubes --gpu 0
```

See [Ice Melting](ice_melting/README.md) for the arch, Bunny download, and replay.
`--frames` selects the number of saved states and video frames, with at least two;
short runs retain the normal time interval between frames.

Fire-X GS uses the shared Warp / gsplat environment and Matplotlib for its
diagnostic reports:

```bash
python -m firex_gs.fetch --scene all
python -m physstudio run firex firewoods --gpu 0
```

See [Fire-X GS](firex_gs/README.md) for Playground, Bonsai, frozen replay, and
matched no-water controls. Use `--frames 2 --width 320` for a short pipeline check.

Multi-fluid uses Warp 1.6.2 for simulation and Blender 4.2.9 for rendering:

```bash
python -m pip install -r implicit_mixture/requirements.txt
export BLENDER=/path/to/blender
python -m physstudio run mixture tea --gpu 0
```

See [Multi-fluid](implicit_mixture/README.md) for density inversion, colliding
liquids, and replay. All three scenes are procedural. `--frames` sets both saved
states and video frames, with at least two, at the preset 24 fps.

Ice Solidification uses Warp 1.6.2 for heat and liquid motion, with Blender 4.2.9
for rendering:

```bash
python -m pip install -r ice_solidification/requirements.txt
export BLENDER=/path/to/blender
python -m physstudio run freezing cascade --gpu 0
```

See [Ice Solidification](ice_solidification/README.md) for the cold-finger and
star-casting scenes. All geometry is procedural. Short `--frames` runs retain
the preset simulation interval; use at least two frames.

Tree & Root Growth uses Warp 1.6.2 for coupled root/shoot development and Blender 4.2.9
for rendering:

```bash
export BLENDER=/path/to/blender
python -m physstudio run rhizomorph oak_taproot --gpu 0
```

See [Tree & Root Growth](rhizomorph/README.md) for Maple, Birch, resource controls, and
replay. All geometry is procedural. `--frames` controls video sampling over the
full development trajectory; the method harness exposes `--steps` for shorter
simulations.

Windy Trees uses the shared Warp 1.6.2 environment, Blender 4.2.9 with
Cycles/OptiX, and FFmpeg:

```bash
export BLENDER=/path/to/blender
python -m physstudio run windy_trees oak_taproot --gpu 0
```

The pipeline generates a complete Rhizomorph tree before simulating wind. No
asset download or additional Python dependencies are needed. `--frames` shortens
the wind trajectory at the normal time step, with at least two frames; the tree
still completes 180 development steps. See [Windy Trees](windy_trees/README.md)
for the three scenes, numerical checks, and frozen-state replay.

Magnetic Rigid Bodies uses the shared Warp 1.6.2, NumPy/SciPy, and Pillow
packages, Blender 4.2.9 with Cycles/OptiX, and FFmpeg:

```bash
export BLENDER=/path/to/blender
python -m physstudio run magnetic_rigid compass_garden --gpu 0
```

All three scenes are procedural. `--frames` shortens the recording at the normal
30 fps and 120 Hz base physics rate, with at least two saved states. The full
body/sample resolution and camera/actuator timeline are retained. See
[Magnetic Rigid Bodies](magnetic_rigid/README.md) for the crane, globe, numerical
checks, and saved-state replay.

Thin-Film Bubbles uses the shared Warp, NumPy/SciPy, trimesh and Pillow packages,
Blender 4.2.9 with Cycles/OptiX, and FFmpeg:

```bash
export BLENDER=/path/to/blender
python -m physstudio run thin_film giant_recoil --gpu 0
```

The three presets are procedural. `--frames` records a shorter prefix at full
particle resolution and unchanged physics/camera timing, with at least two
saved states. The pipeline includes MLS surface reconstruction, mesh checks,
and 30 fps encoding. [Run guide and replay](melp_thin_film/README.md).

Robot Pouring uses an isolated MuJoCo Warp / Warp 1.10.1 runtime and the shared
Torch, NumPy, SciPy and Pillow packages:

```bash
python -m pip install -r robot_pouring/requirements.txt
python -m robot_pouring.runtime
python -m physstudio fetch robot_pouring
export BLENDER=/path/to/blender
python -m physstudio run robot_pouring basin --gpu 0
```

The installer writes to `.cache/robot_pouring/runtime/`; other methods retain
Warp 1.6.2. Use a fresh Python process when switching Warp runtimes. The batched
Torch and Gymnasium APIs, PPO commands, environment variables and staged replay
are in [Robot Pouring](robot_pouring/README.md). `--frames` saves a shorter prefix
at full 2,272-particle resolution and unchanged 25 Hz controls, including frame
zero. The three videos use the reference controller.

[Power Plastics](power_plastics/README.md) uses the shared Warp environment,
PyMCubes for the hand surface, a C++17 compiler with OpenMP, FFmpeg with
libx264 and the [OptiX 7.7 headers](https://github.com/NVIDIA/optix-dev/tree/v7.7.0).
The tracer was built on Linux with CUDA Toolkit 12.1 and a compatible NVIDIA
driver. Set `CUDA_HOME` for this command if your default toolkit differs.

```bash
python -m pip install -r power_plastics/requirements.txt
git clone --branch v7.7.0 --depth 1 https://github.com/NVIDIA/optix-dev.git .cache/optix-dev
export OPTIX_ROOT="$PWD/.cache/optix-dev"
python -m physstudio run power_plastics letters --frames 3 --width 320 --gpu 0
```

The three scenes are procedural. A short run preserves resolution, the
timestep, future particle births and the camera path. Use a width divisible
by 32 for 16:9 output. The [run guide](power_plastics/README.md) covers
simulation-only use, resuming, rendering and video encoding.

## Dynamic Duo

Use the base Python environment, a C++17 compiler, Eigen 3 headers and a
CUDA toolkit with nvcc. For film output, install Blender 4.0.2 with Cycles
and OptiX support, plus FFmpeg with libx264 and ffprobe. The first run
compiles the native solver locally. No asset download is needed.

```bash
python -m pip install -r dynamic_duo/requirements.txt
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export BLENDER="$(command -v blender)"
python -m physstudio run dynamic_duo boat --frames 3 --width 320 --gpu 0 --output outputs/duo_test
```

Set `EIGEN3_INCLUDE_DIR` if the headers are outside `/usr/include/eigen3`.
The [run guide](dynamic_duo/README.md) covers the three presets, checkpoint
recovery, the alternate full-tank camera and the staged workflow.

## Anthesis

The shared environment includes Warp, NumPy, SciPy and Pillow. For just
the flowers, install `python -m pip install -r anthesis/requirements.txt`
and run from the checkout. Use Blender 4.0.2 with Cycles, FFmpeg with
libx264 and ffprobe. Set `BLENDER` if Blender is outside PATH.

```bash
python -m physstudio run anthesis lily --gpu 0 --frames 5 --width 320 --output outputs/lily_test
```

GPU rendering uses OptiX. Use `--gpu cpu` for both CPU simulation and
rendering. A short run samples the entire bloom with the same 6,144
transport steps. The optional OpenUSD exporter requires `usd-core==24.8`.
See the [run guide](anthesis/README.md) for simulation controls and replay.

## Black Holes

Use the shared Linux environment with CUDA-enabled PyTorch, Warp,
NumPy, SciPy and Pillow. To run only these films from the checkout,
install the CUDA build of PyTorch above, then run
`python -m pip install -r black_holes/requirements.txt`.
Install a CUDA toolkit supporting your GPU, a compatible C++17 host
compiler, FFmpeg with libx264 and ffprobe. Set `CUDA_HOME` to the toolkit
root or put `nvcc` on PATH.

```bash
python -m physstudio run black_holes corona --gpu 0 --frames 5 --width 320 --output outputs/lens_test
```

The first run builds a local CUDA library and generates the background
maps. Short previews keep the full trajectory and render its first frames.
See the [run guide](black_holes/README.md) for replay and parallel rendering.

## AnisoMPM

Use Linux, Python 3.10, a CUDA-capable NVIDIA GPU and Blender 4.2.9 with
Cycles. Install a C++17 compiler with OpenMP, Python development headers,
Eigen 3, curl and FFmpeg with libx264 and ffprobe. The surface stage builds
its extension inside the output directory. Set `CXX`, `EIGEN3_INCLUDE_DIR`
or `BLENDER` to override `g++`, `/usr/include/eigen3` or `blender`.

```bash
python -m pip install -r anisompm/requirements.txt
python -m physstudio fetch anisompm
python -m physstudio run anisompm orange --gpu 0 --frames 4 --width 320 --output outputs/orange_test
```

Only Dongpo Pork and Beef need the download. The [run guide](anisompm/README.md)
covers checkpoints, frame selection and rendering from a saved simulation.

## Smoke Splats

Use the base CUDA environment above with FFmpeg, libx264 and ffprobe.
Only Suzanne needs [Blender 4.2 LTS](https://www.blender.org/download/lts/4-2/)
to generate a mesh once. Put `blender` on PATH or set `BLENDER` to its executable.

```bash
python -m physstudio run smoke_splats biplume --gpu 0 --frames 4 --width 320 --output outputs/smoke_test
```

The [run guide](smoke_splats/README.md) covers all three presets and replay
from recorded particle positions. No training or asset download is required.

## Hydraulic Press

Use a CUDA GPU, Blender 4.2 with OptiX and FFmpeg with libx264. Set
`BLENDER` if the executable is outside your PATH. Only porcelain requires
the additional PyBullet wheel.

```bash
python -m pip install -r hydraulic_press/requirements.txt
python -m physstudio run hydraulic_press can --gpu 0 --frames 3 --width 320 --output outputs/press_smoke
```

See the [run guide](hydraulic_press/README.md) for the three full recordings.

## Everyday Physics

From the repository root, choose one guide below and install its `requirements.txt`. Use FFmpeg with libx264 and ffprobe for the videos. For Cycles scenes, set `BLENDER_BIN` to the Blender executable if it is outside PATH.

| Guide | Simulation | Rendering and additional tools |
| --- | --- | --- |
| [Pipetting](pipette_lab/README.md) | Warp | Blender Cycles |
| [Computer cleaning](computer_cleaning/README.md) | Warp | Blender Cycles |
| [Sponge and water](sponge_lab/README.md) | Warp, SciPy | C++14 compiler for liquid surfaces, Blender Cycles |
| [Paper](paper_lab/README.md) | Warp | Warp ray tracing with bundled surface maps |
| [Pillowcases](nedo_pillow/README.md) and [garments](nedo_garments/README.md) | External NeDO Standalone and checkpoint | Separate CUDA environment, Blender Cycles |

The NeDO guides explain how to set `NEDO_ROOT` and `NEDO_PYTHON`. Keep the NeDO environment separate from the main installation. A dry run only prints the command and needs no GPU or model download.

```bash
python -m physstudio run nedo_garments trousers --gpu 0 --dry-run
python -m physstudio run paper_lab tear --gpu 0 --frames 3 --width 320 --output outputs/paper_smoke
```

Choose a fresh output directory for each run. A short render can still require the complete simulation for trajectory checks. See individual guides for the meaning of `--frames`.

## Manipulation and Material Response

All 39 presets use NVIDIA Warp on CUDA and Blender 4.2.9 with Cycles and OptiX. Install FFmpeg with libx264 and ffprobe. Set `BLENDER_BIN` to the Blender executable if needed. From the repository root, install the requirements of the selected package in a separate Python environment. For example, to inspect the launch command and then render the first 12 frames of the two-hand cube scene, run

```bash
python -m physstudio run cube_manipulation duo --gpu 0 --dry-run
python -m pip install -r cube_manipulation/requirements.txt
python -m physstudio run cube_manipulation duo --gpu 0 --frames 12 --width 512 --output outputs/cube-test
```

Choose a fresh output directory. The simulation covers the full trajectory even for a short render. Omit the frame and width overrides to produce a full clip. Each package guide describes the model assumptions, files and checks for its presets.

- [Cube Manipulation](cube_manipulation/README.md) · `solo`, `duo`, `robot`
- [Cables and Connectors](cables_connectors/README.md) · `usbc`, `ethernet`, `ribbon`
- [Boxes and Packaging](boxes_packaging/README.md) · `carton`, `pizza`, `unbox`
- [Clips and Latches](clips_latches/README.md) · `cableclip`, `buckle`, `battery`
- [Elastic Fitting](elastic_fitting/README.md) · `casefit`, `earbud`, `oring`
- [Bags, Pouches and Fasteners](bag_fasteners/README.md) · `ziplock`, `zipper`, `snack`
- [Office Supplies](office_supplies/README.md) · `stapler`, `paperclip`, `stamp`
- [Adhesion and Peeling](adhesion_peeling/README.md) · `protector`, `tape`, `label`
- [Suction Cups](vacuum_suction/README.md) · `glass`, `repair`, `hook`
- [Baking and Cooking](baking/README.md) · `bread`, `cookie`, `pancake`
- [Inflation and Deflation](pneumatic_membranes/README.md) · `pack`, `balloon`, `cushion`
- [Condensation](condensation/README.md) · `cola`, `mirror`, `wiper`
- [Non-Newtonian Fluids](non_newtonian/README.md) · `paste`, `ketchup`, `oobleck`

# Release validation

The original checks used Linux and an RTX 3090 with the environment in [INSTALL.md](INSTALL.md). For additional environments and test coverage, see each method guide.

| Area | Completed checks |
| :--- | :--- |
| Rain | Shallow-water and particle checks; GPU occlusion; simulation and rendering |
| Splashing | Density relaxation and contact balance; simulation and rendering |
| Locomotion | FEM assembly against the NumPy reference; contact, affine binding, Gaussian splitting; simulation and rendering |
| Magnetism | Nonlinear field solve and discrete operators; Gaussian binding; simulation, rendering, trajectory audit |
| Snow | Free fall, plasticity, friction, deposition; depth rendering; simulation, rendering, mass/contact audit |
| Lava | Free fall, mass and heat balance, rheology, impact; all three scene simulations, rendering, and replay audits |
| Water + Sand | All three pipelines; conservation, porous equilibrium, resolution-scaled drag, grain attachment, and same-state rendering |
| Plant Wilting | Public-asset hashes, isolated Newton installation, all three pipelines, transport and binding checks |
| Storms | Moisture and latent heat, pressure projection, wall contact, dust transport, occlusion; all three pipelines and frozen-state rendering |
| Lightning | Poisson accuracy, gauge invariance, conductor enhancement, charge balance, occlusion; all three pipelines and frozen-state rendering |
| Capillary Contact | Energy/contact derivatives, surface-current operators, solid gaps, volume; all three simulation/render pipelines |
| Ice Melting | Heat and latent energy, rigid ice, liquid density, wetting kernels; all three simulation/render pipelines |
| Fire suppression | Reaction and water-energy balance, gas/solid boundaries, wood conduction, carbonization; all three pipelines and frozen-state rendering |
| Rhizomorph | All three growth/render pipelines; soil conservation, nutrient tropism, root/rock clearance, allocation, and frozen-state rendering |
| Windy Trees | All three growth/wind/render pipelines; implicit mechanics, damping, air feedback, dense paths, and frozen-state rendering |
| Magnetic Rigid Bodies | Three public pipelines, magnetic/contact checks, full audits and frozen-state rendering |
| Thin-Film Bubbles | Three public pipelines, conservative transfers, implicit operators, continuous contact, full audits and frozen-state rendering |
| Robot Pouring | CPU MuJoCo parity, liquid/load balance, independent resets, Gymnasium API, three public pipelines and frozen-state rendering |
| Power Plastics | Three GPU pipelines, transport, finite walls, liquid topology, and full-resolution replay |
| Dynamic Duo | Three GPU pipelines, contact, APIC transfer, journal bearing, recovery and full-resolution replay |
| Anthesis | Three GPU pipelines, transport and bending controls, 504 states, OpenUSD export and full-resolution replay |
| Black Holes | Three GPU pipelines, light paths, disk transport, orbit, 696 trajectory samples and full-resolution replay |
| AnisoMPM | Three full-particle GPU runs, constitutive checks, 515 saved states and 12 full-resolution replay frames |
| Smoke Splats | Three forward GPU runs at full grid resolution, Gaussian projection and MP4 encoding |
| Launcher | 138 preset command plans, including 39 Manipulation and Material Response scenes |
| Downloads | ZIP extraction, CRC-checked cache, destination confinement; SuperSplat manifest, conversion, and camera setup |
| Media | 141 packaged MP4s with preview files and hashes, including the overview and PhysSkin × NeDO |
| Package | Wheel includes all method modules, reference attribution, and Plant Wilting, Ice Melting, and Fire-X GS runtime/download metadata |
| Source | Python syntax, English text, portable paths, local documentation links |

## Gallery encoding

The README opens with the [PhysStudio overview](media/overview.mp4).
It runs for 30 seconds at 1280 × 720 and 24 fps, with six five-second grids.
The last two grids start at 0:20 and 0:25. The 800 × 450 animated WebP
preview follows the same sequence at 8 fps. The PhysSkin × NeDO comparison
retains all 2,468 source frames at 30 fps with AAC audio. Both videos use
fast-start H.264. The [manifest](media/manifest.json) records the packaged
files.

The gallery uses fast-start H.264. We re-encoded 57 existing videos with
libx264 at CRF 19–21 and kept their original frame counts, dimensions,
presentation timestamps and color tags. The 61 earlier MP4s now occupy
182.50 MB, down from 248.39 MB. The three additional Power Plastics clips
add 9.02 MB. Original GIF and JPG previews are unchanged.

Across the 57 re-encodes, the minimum per-video mean SSIM was 0.9852 and
the minimum PSNR was 42.34 dB, measured on decoded YUV against
the previous MP4s. This is lossy compression. The official MeGAS video,
Giant Bubble Recoil, Basin Transfer and Precision Pour retain their original
files. The [manifest](media/manifest.json) records current hashes.

Dynamic Duo adds three full-length 24 fps H.264 videos at 1280 × 720,
using 8.10 MB in total compared with 40.02 MB for the 1080p masters.
The comparison below measures compression against Lanczos downscales
of the masters at the same output resolution.

| Film | Frames | MB | CRF | Mean SSIM | PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Honey on Chintz | 288 | 4.96 | 22 | 0.9860 | 41.70 dB |
| Colored Sand | 144 | 2.29 | 22 | 0.9882 | 42.51 dB |
| Bronze Launch | 240 | 0.85 | 25 | 0.9927 | 47.13 dB |

Anthesis adds three seven-second films at 1280 × 720, each with 168
frames at 24 fps. CRF 24 reduced the combined size from 11.01 MB to
2.02 MB. Against Lanczos downscales of the 1080p masters, the lowest
mean SSIM was 0.9902 and the lowest PSNR was 44.64 dB.

Black Holes adds three 24 fps films at 1280 × 720. The clips retain all
696 frames and their timestamps. The combined size fell from 58.94 MB
to 10.16 MB. The measurements compare with Lanczos downscales of the
1080p recordings.

| Film | Frames | MB | CRF | Mean SSIM | PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| The Last Orbit | 216 | 3.73 | 21 | 0.9807 | 43.07 dB |
| Einstein Crossing | 192 | 2.97 | 21 | 0.9815 | 43.49 dB |
| Mutual Eclipse | 288 | 3.46 | 23 | 0.9831 | 43.15 dB |

AnisoMPM adds 209, 120 and 120 frames at 24 fps in showcase order.
The three 1280 × 720 H.264 clips total 6.79 MB, down from 29.10 MB for the
1080p masters. Every presentation timestamp matches. Mean SSIM against the
masters downsampled with Lanczos ranges from 0.9873 to 0.9898.

Smoke Splats adds three 960 × 1080 H.264 movies totaling 3.24 MB. Each
contains 216 frames at 30 fps. The gallery uses the original encodes and
the GIFs and posters derive from those files.

## Method checks

The original release checks below refer to the files at each method’s
introduction, before gallery compression.

End-to-end checks render two video frames; Rhizomorph runs its complete 180-step
development trajectory. The Playground
rain showcase was also regenerated for its full 240 frames from the release
preset. The other showcase videos are the completed runs collected from the
original experiments. Sixteen core physics and rendering modules retain the
same Python syntax trees after import-path normalization and formatting. Five
LavaGS core modules also match their experiment versions after import-path
normalization. The packaged Calico demo uses the final 80-degree orbit.

Run the packaging check from the repository root:

```bash
python tools/check_release.py
```

The method READMEs list their numerical and GPU validation commands.

Thirteen Water + Sand solver, rendering, and validation modules match the
development version after import-path normalization and formatting. Shared
camera, video, and sampling helpers also match. Each of its three presets
completed a two-frame simulation, Gaussian render, and video audit at the full
128 × 84 × 75 simulation resolution. Same-state rendering was compared at
1280 × 800. The showcase contains the completed 180-frame trajectories.

Seven Plant Wilting core modules match the development version after import-path
normalization. The release workflow checks all three two-frame pipelines at
640 × 360, using the pinned public models and Newton installation. The Ficus
renderer reproduces five full-resolution showcase frames pixel for pixel.
The three plant showcase videos contain the complete reviewed trajectories.

Four StormGS core modules match the development version after import-path
normalization and formatting. Each of its three presets completed a two-frame
simulation, Gaussian render, and video audit. Nine frozen showcase keyframes
reproduce the development renders pixel for pixel at native resolution. The
three showcase videos contain 240 frames each. The wheel includes the StormGS
modules, scene calibrations, run guide, and reference metadata.

ThunderGS preserves the development solver and renderer after formatting.
All three presets regenerate their three discharges and complete a two-frame
Gaussian render, video audit, and gallery build. Nine full-resolution frozen
keyframes reproduce the development images pixel for pixel. The three released
videos contain 240 frames at 30 fps; the wheel includes all ThunderGS modules,
scene calibrations, run guide, and paper/asset references.

Capillary Contact keeps ten simulation and numerical-check modules byte-identical
to the accepted development version. Each exported preset completed a two-frame
simulation at the full 96 x 77 resolution, its numerical and trajectory checks,
a Cycles render, and video decoding. The complete showcase contains the accepted
180-frame orchard and 240-frame stirred cluster and paperclip trajectories.
All nine published MP4/GIF/JPG files match the approved originals; every GIF
frame and all three videos decode. Fresh Poly Haven downloads match the orchard
source assets. The wheel includes the solver, renderer, checks, run guide, and
paper/asset references.

Ice Melting keeps five core modules byte-identical to the development version;
its renderer matches after root-path normalization. All three presets completed
two-frame pipelines at the full particle resolution, including numerical checks,
mesh reconstruction, Cycles rendering, and video encoding. Cubes and arch run
without downloaded models. A fresh Bunny download matches its pinned SHA-256.
Two frozen Bunny frames were compared at 1280 x 800 with a maximum channel
difference of one 8-bit intensity level. The released videos match the three
approved 240-frame originals, including Bunny's updated wetting film; every GIF
frame decodes. The wheel includes the solver, renderer, checks, run guide, and
source metadata.

Fire-X GS preserves seven core physics and execution modules after import-path
normalization and formatting. All three presets completed two-frame pipelines
at their full simulation grid resolutions, including numerical checks, Gaussian
rendering, material and carbonization audits, and video/report generation.
Freshly prepared Playground and Bonsai material arrays match the development
assets exactly. Nine frozen frames reproduce the development images pixel for
pixel at 1280 x 800. The released videos match the accepted 420-frame Firewoods
and 450-frame Playground and Bonsai originals; every GIF frame decodes. The
wheel includes the modules, scene calibrations, run guide, CIE table, and
reference attribution.

Multi-fluid preserves the validated solver, scene, transport, surface, and
rendering implementation after portable imports and preset selection. All three
presets completed two-frame pipelines at their full particle resolution through
the shared launcher, including numerical checks, simulation audits, Cycles
rendering, and video decoding. Frozen tea and collision frames agree with the
development renders within one 8-bit channel level at 1280 x 800. The three
showcase MP4s match the approved files; every GIF frame decodes. The wheel
includes all modules, the control preset, run guide, and paper references.

Ice Solidification preserves twelve core modules after portable import and
root-path normalization. All three presets completed two-frame pipelines at
their full particle resolutions through the shared launcher, including heat
and contact audits, surface reconstruction, Cycles rendering, and MP4 decoding.
The packaged latent-heat, closed-exchange, isothermal, and Stefan-front checks
pass. Six frozen-state frames reproduce the reviewed images within one 8-bit
channel level at 1280 x 800. The three MP4s match the accepted originals;
every GIF frame decodes. The wheel includes all modules, cooling presets,
run guide, and paper references.

Rhizomorph preserves the development solver, presets, and checks after formatting.
All three presets completed 180 growth steps through the shared launcher,
including resource/trajectory audits, two-frame Cycles renders, and video decoding.
Transport checks pass for equilibrium, water/nutrient conservation, sealed cells,
and nonnegativity; all 256 paired root tips respond to the reversed nutrient
field. Three frozen frames reproduce the development images within one 8-bit
channel level at 960 x 1080. The released MP4s match the accepted 240-frame
originals, every GIF frame decodes, and the wheel includes the modules, run guide,
method notes, reference metadata, and attribution.

Windy Trees preserves seven core solver, scene, asset, simulation, flow and
rendering modules after import/root-path normalization. All three presets
completed 180-step source growth and two-frame wind/render/encode pipelines
through the shared launcher at the normal 15,732-air-particle resolution.
Independent matrix-free/dense mechanics and analytic damped-oscillator checks
pass, as do fixed-root, segment-length, tree/air force balance, recorded-flow
endpoints, and matched crown-feedback checks. Regenerated trees retain the
showcase topology; small floating-point differences remain in the GPU states.
Nine frozen frames reproduce the development renders within one 8-bit channel
level at 1280 x 720. The three 301-frame showcase MP4s match the accepted files,
all GIF frames decode, and the wheel includes the modules, dense recording
preset, run guide, method/flow notes, references and shared rendering helpers.

Magnetic Rigid Bodies preserves six implementation/check modules byte for byte;
its renderer differs only in the portable repository root. All three presets
completed two-frame pipelines through the shared launcher at their full body
and magnetic-sample resolutions, including physical audits, Cycles rendering,
and verified MP4 encoding. Six numerical checks and all three complete
showcase audits pass. Regenerated crane/globe prefixes match the accepted
states exactly; compass quaternion and angular-velocity differences are below
1.2e-13 and 3.8e-11 respectively. Nine frozen frames agree at 1280 x 720 within
two 8-bit channel levels (mean below 0.018). The three showcase MP4s match the
accepted originals, and all GIF frames decode. Existing 51 CLI plans, media
records, and showcase order are preserved. See the
[method validation](magnetic_rigid/VALIDATION.md) for measured results.

Thin-Film Bubbles preserves eleven implementation/check modules byte for byte.
All three presets completed three-frame public-CLI pipelines at full particle
resolution, including recording and mesh audits, Cycles renders and verified
encoding. Analytic geometry, conservative scatter, compatible pressure/CG,
force balance and continuous/unilateral contact checks pass, as do all three
complete recording audits. State-prefix differences are below 4.1e-13 m and
1.2e-10 m/s; nine frozen 1280 x 720 renders differ by at most one 8-bit channel
level (mean below 0.000054). Resume preserves PNGs and rejects changed settings.
The accepted MP4s are unchanged, all GIF frames decode, and the wheel includes
the solver, reconstruction, renderer, harness, checks, guides and references.
Existing 54 command plans, 55 media records and 21 showcase sections are
preserved. See [method validation](melp_thin_film/VALIDATION.md) for measurements
and the intact-film collision scope.

Robot Pouring passes 14 physical/API checks in its isolated MuJoCo Warp runtime.
All three public pipelines complete three saved frames at 2,272 particles,
including fluid surfaces, Blender rendering and encoded telemetry. Their
particle and joint-position prefixes match the accepted recordings exactly;
joint velocities differ by at most 2.99e-8 rad/s. Nine full-resolution frozen
renders differ by at most one 8-bit channel level (mean below 0.000047).
Render resumes preserve PNGs and reject changed settings. A 128-transition
PPO check updates and reloads a policy; task convergence is not established.
The wheel includes all 26 method files, notices and asset pins; installed-wheel
imports pass, and the existing 315 package files remain unchanged except for
the separately updated launcher. The three showcase videos retain the reviewed
Google Sans typography. [Method validation](robot_pouring/VALIDATION.md).

Power Plastics ran each preset for three frames through the public
launcher, including numerical and film checks, OptiX rendering and full H.264
decoding. The simulations use the same initialization as the complete
144-frame recordings. The [method validation](power_plastics/VALIDATION.md)
includes numerical tolerances and frozen-state comparisons.

Dynamic Duo ran three samples per shot through the launcher and checked
all five simulation prefixes against their recordings. Four full-resolution
renders from saved states differed by less than 0.05 on average per 8-bit
color channel. See [method validation](dynamic_duo/VALIDATION.md) for
the full recording audits, numerical checks and recovery tests.

Anthesis passed the CPU and GPU checks. All 504 recorded states matched
on replay. The [method validation](anthesis/VALIDATION.md) covers water
supply, bending, rendering differences and the limits of layer contact.

Black Holes passed the single-lens capture, escaped-ray, disk transport
and orbit tests. All 18 replayed 1080p frames matched the recordings
byte for byte. See [method validation](black_holes/VALIDATION.md) for
the measured errors and the scope of the binary approximation.

AnisoMPM completed four frames per scene through the launcher with the
original settling intervals and particle counts. The surface reconstruction
matched all three saved edge histories and the sampled mesh arrays exactly.
See [method validation](anisompm/VALIDATION.md) for the numerical tests and
replay comparison.

Smoke Splats ran four movie frames per scene through the launcher at
320 × 360. The grid, emission rates, time steps and camera timing match the
full scenes. See the [smoke checks](smoke_splats/VALIDATION.md) for the
recorded flow and solid-boundary diagnostics.

## Hydraulic Press

[Hydraulic Press validation](hydraulic_press/VALIDATION.md) covers the
three CUDA workflows, geometry and contact tests, short launcher runs,
full-length state checks and the limits of the reaction estimates.

## Everyday Physics

The 18 square films contain 3,720 frames over 153 seconds. Transfer Pipette runs at 30 fps. The other 17 films run at 24 fps. The [manifest](media/manifest.json) identifies each packaged MP4 by SHA-256. Run `python tools/check_release.py` to verify the packaged videos and local documentation links.

| Project | What to inspect |
| --- | --- |
| [Pipetting](pipette_lab/VALIDATION.md) | Liquid volume, dose events and bridge separation |
| [Computer cleaning](computer_cleaning/VALIDATION.md) | Particle accounting, contact and transport |
| [Sponge and water](sponge_lab/VALIDATION.md) | Absorption, compression and water balance |
| [Paper](paper_lab/VALIDATION.md) | Crease motion, opening seams and tissue extraction |
| [Pillowcases](nedo_pillow/VALIDATION.md) | Cover geometry and contact with the rigid forms |
| [Garments](nedo_garments/VALIDATION.md) | Gripper release order, rail contact and self-intersection checks |

The 18 downloadable H.264 videos retain the original 1080 x 1080 resolution, timing and frame counts. Encoding with libx264 at CRF 20-24 reduced the total from 158.94 MiB to 43.96 MiB. Per-clip mean SSIM against the original encodes ranges from 0.9762 to 0.9916. Animated WebP previews run at 8 fps at 280 x 280. Both formats use lossy compression.

## Manipulation and Material Response

These 39 recordings use 144 frames at 24 fps and 1080 × 1080 pixels. The H.264 distribution copies total 82.71 MB, down from 179.40 MB. The lowest per-clip mean SSIM against the first encodes was 0.9766. The manifest hashes refer to the distribution copies. WebP previews use 280 × 280 pixels at 8 fps.

The guides below report the original simulation checks. Packaging checks cover launch plans, source and asset integrity, links and media decoding. They do not constitute a second GPU run.

- [Cube Manipulation](cube_manipulation/VALIDATION.md)
- [Cables and Connectors](cables_connectors/VALIDATION.md)
- [Boxes and Packaging](boxes_packaging/VALIDATION.md)
- [Clips and Latches](clips_latches/VALIDATION.md)
- [Elastic Fitting](elastic_fitting/VALIDATION.md)
- [Bags, Pouches and Fasteners](bag_fasteners/VALIDATION.md)
- [Office Supplies](office_supplies/VALIDATION.md)
- [Adhesion and Peeling](adhesion_peeling/VALIDATION.md)
- [Suction Cups](vacuum_suction/VALIDATION.md)
- [Baking and Cooking](baking/VALIDATION.md)
- [Inflation and Deflation](pneumatic_membranes/VALIDATION.md)
- [Condensation](condensation/VALIDATION.md)
- [Non-Newtonian Fluids](non_newtonian/VALIDATION.md)

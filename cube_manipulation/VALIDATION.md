# Validation of the three cube sequences

The figures below come from the recorded CUDA runs and their saved trajectories. The [machine-readable results](references/validation.json) include per-move figures, state and movie identifiers, solver and renderer hashes, and the Blender settings. [Source checksums](references/checksums.json) identify the supplied solver, renderer, calibration and asset files. The packaging checks used archived states without running a new simulation or render.

## Recorded outcomes

| Check | Solo | Duo | Robot |
|---|---:|---:|---:|
| Quarter turns completed | 4 | 5 | 9 |
| Incorrect stickers, start → finish | 12 → 0 | 16 → 0 | 40 → 0 |
| Peak combined normal load, N | 2.634 | 2.533 | 8.448 |
| Peak absolute contact torque, mN m | 22.43 | 23.11 | 18.35 |
| Maximum final angle error, rad | 7.35 × 10⁻⁶ | 2.44 × 10⁻⁵ | 7.55 × 10⁻⁸ |
| Maximum frictionless motion, rad | 0 | 0 | 0 |
| Maximum bearing residual, N m | 2.30 × 10⁻⁸ | 1.30 × 10⁻⁸ | 2.18 × 10⁻⁸ |

Each sequence ended with every sticker restored and all 26 cubie positions and orientations at home. The maximum residual measures the discrepancy between the recorded angular momentum update and the applied torque after resistance. The validator requires it to be below 2 × 10⁻⁷ N m. The robot archive also passed checks for agreement of opposing jaw travel, active rotary stroke, normal force, traction bounds and saved cubie poses. Its peak difference between actuator and layer angles was 0.301°. The robot check covers commands and states. It does not test CAD interference of the machine.

## What the second finger contributes

| Measurement | Solo | Duo |
|---|---:|---:|
| Frames with both contacts, out of 60 loaded frames | 59 | 60 |
| Time with both fingers delivering positive power per turn | 0.305–0.375 s | 0.256–0.258 s |
| Second finger share of positive work | 31.1–39.7% | 39.9–41.6% |
| Absolute release angles | 61.13–81.81° | 77.41–77.56° |
| Largest turn with first contact only | 20.28° | 15.07° |
| Largest turn with second contact only | 12.14° | 11.37° |

Each finger delivered positive net work over every stroke. Positive work share integrates the positive part of each finger's torque times the layer angular velocity, then divides by the sum of both positive integrals. In every single-contact control the layer returned to within 0.002° of the starting orientation. These controls use the same trajectories, loads on the retained finger, detent and friction as the paired trials. A different preload or trajectory could change what a single finger can do.

## Hand geometry

The [hand auditor](hands/verify.py) reconstructs the 22-hinge poses, checks joint limits and compares the measured mesh contacts to the force logs. Wrist translation and rotation remained zero in both scenes. Seventeen hinges moved more than one degree in solo, and eight per hand did so in duo. At the saved frames the minimum rigid-shell clearance was 0.078 mm in solo and 0.084 mm in duo. Maximum sampled soft compression was 0.386 mm and 0.381 mm respectively. Higher-rate contact estimates are recorded separately in the solver results.

No unintended cubie contact or eligible hand-mesh crossings were detected. The minimum projected separation between the two hands along the tilted stage X axis was 1.39 mm. Intersecting axis-aligned bounding boxes alone do not imply mesh penetration. Geometric checks use the 144 saved poses and conservative cubie, floor, pedestal and seat envelopes. They exclude same-link, direct parent and explicitly excluded mesh pairs. Individual wrist fasteners, cables, posts and between-frame contacts remain unchecked. The measurements describe simulated geometry and do not establish hardware tolerances.

## Rechecking a recording

The harness runs the relevant validator before rendering. To audit existing outputs again from the repository root, use the directory containing each scene's `state.npz` and `metrics.json`.

```sh
python cube_manipulation/hands/verify.py solo outputs/cube-solo/solo
python cube_manipulation/hands/verify.py duo outputs/cube-duo/duo
python cube_manipulation/robot/verify.py robot outputs/cube-robot/robot
```

These commands refresh `geometry.json` without integrating dynamics. The reference films use Blender 4.2.9 LTS, Cycles OptiX, seed 1441 and 20 samples at 1080 × 1080. Frames 35 in solo and 29 in duo cut to a closer fixed camera. The robot shot moves continuously. The harness checks the exported H.264 stream with ffprobe and decodes the whole file with FFmpeg. Video hashes identify the reference encodes and can change across renderers and encoders.

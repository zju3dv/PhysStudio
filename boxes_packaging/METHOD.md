# Boxes and Packaging models

The forming die uses `solve_carton.py`. Lid closure and tape removal use `solve.py`. Both scripts expose all three scene names. The [presets](presets.json) select the exact source revision behind each recording.

## Dynamics and controls

Each Warp launch integrates a production trajectory and a matched control on separate CUDA lanes. These small reduced systems use ordered time steps, with 64 steps per frame interval. Units are millimetres, radians and seconds. Torque coefficients include the effective inverse inertia. Fold lines are exact kinematic connections between rigid sheet facets, with opposite panels constrained to the same mode. Independent hinge angles and tape nodes evolve under loads. No rendered board angle is prescribed by a keyframe. The camera, lights and fixed contents have no mass in the solver.

- **carton** uses a cruciform blank on a split rotary die. The four ramps in `form` set end and side shoe rotations followed by dust and cover tools. Unilateral angular penalties transfer load to the facets. The `crease` law combines a spring, rate damping, dry friction, gravity and a plastic return at 0.029 rad of elastic rotation. The minor flap limits cover rotation through a tip-plane clearance with 3 mm board thickness. The comparison disables plastic rest-angle updates. The lower tools remain supporting the walls after the upper tools withdraw.
- **pizza** uses a spring-loaded suction head. The two strokes in `close_lid` command the compliant drive and the head vents at 5.06 s. The rear crease and gravity oppose one another. A 38 mm tongue has a bending mode measured from perpendicular to the cover. Outward tip position and penetration set the force from the tapered slot and velocity-dependent friction. Once the tip clears 22 mm within the keeper, a one-way shoulder stop resists reopening. The comparison omits this stop. The tab's side barb compliance is condensed into engagement, and the vacuum cup follows the loaded surface until venting.
- **unbox** uses a 42 mm wide strip with 65 longitudinal stations and a pre-lifted 36 mm tab. `clamp_position` drives the free tab. Verlet prediction and alternating length projections include curvature smoothing, seam contact, and irreversible cohesive failure at a combined opening and shear distance of 0.68 mm. Surviving adhesive sites transfer vertical reactions and resist transverse seam rotation in parallel. The preload in the scored hinges opens the major flaps as the seam releases. A clearance constraint holds the minor ears beneath them. The comparison starts without glue. The insert and rangefinder are stationary.

Edit the physical constants or actuator strokes in the selected solver for new experiments and rerun the solver before rendering. Matching geometry dimensions in render.py must also change if panel dimensions change. The seed 731 controls procedural dressing. Simulations are deterministic and do not use random forcing.

## Cache and validation

`state.npz` contains two 144 by 11 arrays, `q` for the shot and `control` for its comparison. Unused columns are zero. Columns are in the following order.

| Shot | Columns from zero |
| --- | --- |
| carton | End wall, side wall, dust, cover, corresponding four die rotations, dust and cover plastic rest angles, signed cover clearance in mm |
| pizza | Lid, tongue flex, commanded drive angle, lift fraction, insertion depth in mm, outward tip in mm, capture flag, guide acceleration |
| unbox | Outer and inner opening angles. Additional tape array has shape (144,65,2) with x and height above the seam. Bonds array has shape (144,65). |

`metrics.json` records the solver SHA256, environment, trace samples, checks and limitations. The verifier uses only that file and the Python standard library. It checks timing, backend, finite series, physical event ordering, end states and separation from the comparison. It checks digest format without requiring the currently installed solver to be identical to an archived version. It cannot assess image quality or prove that an arbitrary archive matches its metadata.

These are reduced demonstrations. The crease coefficients and cohesive threshold are effective parameters without specimen calibration. Collision handling is local to the operative folds, lip and seam. Panel buckling, detailed flute contact, film twist, free tape self-collision and full tool-body collision are omitted. A narrow liner joint, a corrugated cut edge and score detailing are reconstructed from the simulated rigid facets. The camera moves independently for inspection.

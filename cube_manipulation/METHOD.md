# Contact-driven cube turns

## A constrained puzzle

Each experiment uses a 63 mm cube with an assumed mass of 86 g and a 21 mm cubie pitch. A fixture holds the core and inactive layers. A single outer layer of nine cubies rotates during a move. Assigning equal masses to the 26 exterior cubies gives a layer inertia of 1.96923 × 10⁻⁵ kg m². The model accounts for the moment of each cubie around its own center and its offset from the bearing axis.

| Scene | Initial scramble | Commanded inverse |
|---|---|---|
| `solo` | `U R U' R'` | `R U R' U'` |
| `duo` | `U' R U' R' U` | `U' R U R' U` |
| `robot` | `U' F R D' L B' U R' F'` | `F R U' B L' D R' F' U` |

Read each sequence left to right. The upper, right and front faces point along +Z, +X and −Y in the fixture frame. A letter means a clockwise turn viewed from that face. An apostrophe reverses it.

For each move, the actuator trajectory is prescribed. The cube angle θ follows from the applied torque. In SI units the equation is

    I θ̈ = Σᵢ rᵢ Fₜᵢ − C sin(4θ) − b θ̇ − D(θ̇)

The detent term gives stable orientations every quarter turn. Each move begins aligned and at rest. Warp integrates the layer with semi-implicit Euler at 2,304 Hz on CUDA, or 96 steps per saved frame. The solver commits a discrete move only after checking its final angular error against 0.005 rad and its final speed against 0.15 rad/s. Between moves, the next layer starts from the settled discrete orientation. The script compares all transformed cubies against an independent permutation of the 54 facelets after each move.

## Two fingers on one layer

The [bundled Sharpa Wave description](hands/sharpa_wave/README.md) supplies link transforms, hinge axes, 22 joint limits per hand and tactile-pad geometry. Each hand is mounted on a rigid post. Forward kinematics produces every link pose from a fixed wrist and a set of joint angles. A padded angle block supports the puzzle.

The controller in [paths.py](hands/paths.py) uses bounded least squares to fit 33 targets on each pad's arc. The nominal radii are 20.5 mm and 15 mm for the solo right-face turn, and 17.5 mm and 14 mm for the other pairs. Nominal pad compression is 0.38 mm. The two fingers cover a common angular distance along different arcs. The controller interpolates their joint angles at 41 shared samples. A local Jacobian fit adds two unloaded endpoints with a nominal lift of 1.65 mm. [calibration.npz](hands/calibration.npz) contains the resulting eight angle tables, each with 43 rows. The standard harness reads these tables. Running the calibration script directly regenerates them in place, so use a separate source copy for recalibration.

For each finger, the minimum projection of the tactile mesh onto the layer normal gives the signed gap g. The controller averages nearby surface vertices to obtain a local contact location c. For a distal link with rotation A and translation x, the material velocity at c is Ȧc + ẋ. This excludes apparent motion from the contact patch migrating across the fingertip. Projecting the velocity along the circumferential tangent and dividing by the instantaneous contact radius gives the equivalent drive rate φ̇.

Each contact has its own normal spring and tangential bristle state u. The normal load is kₙ max(0, −g). The bristle integrates the tangential slip rate r (φ̇ − θ̇). The trial traction kₜu + cₜu̇ is clipped to the interval ±μFₙ. The solver projects the bristle displacement on slip and clears it at separation. Both contact torques contribute to the same layer equation.

## Opposed rotary chucks

The machine surrounds the puzzle with six tools. A four-pad rotary chuck presses at a radius of 21 mm while the opposing tool advances to support the other face. The central retainers, brake and support reactions are idealized. The shader and geometry show the mechanism, while only the active chuck contributes dynamic traction to the released layer. The command uses a smooth stroke and a maximum nominal compression of 0.48 mm. The machine has separate contact and bearing coefficients.

| Parameter | Hand scenes | Machine |
|---|---:|---:|
| Normal stiffness kₙ, N/m | 3300 | 4400 |
| Bristle stiffness kₜ, N/m | 2300 | 1850 |
| Bristle damping cₜ, N s/m | 8 | 6 |
| Coulomb coefficient μ | 0.61 | 0.89 |
| Peak detent torque C, N m | 0.0159 | 0.010 |
| Bearing damping b, N m s/rad | 0.00110 | 0.00051 |
| Additional drag D, N m | 0 | 0.0022 tanh(θ̇ / 0.80) |

The parameters are illustrative. The hand study uses a firm detent and moderate traction to make cooperation measurable. Hardware calibration, motor tracking, full grasp force balance, radial friction, detailed internal guides and silicone deformation fields are outside the model. Small tile seams are bridged by a planar contact envelope.

## Reading the saved arrays

`p` and `Q` give the 26 cubie positions and rotation matrices. The hand archives store wrist and link matrices plus joint angles. The machine archive stores six angle and gap commands in `robot`. A move's `trace` columns are layer angle, speed, total contact torque, combined normal force, drive angle and gap. In the paired model the last two columns refer to the first finger. Its `tactile` array contains the material angle, radius and gap for each finger, and `forces` stores torque and normal load for each.

For m moves, the first m jobs hold the displayed runs. The next m jobs have zero friction. The hand solver includes two more blocks with only the first contact and only the second contact respectively. In each of those trials the other normal load is zero. The remaining finger follows exactly the same commands, with no change to the remaining contact parameters or bearing. This comparison tests the prescribed strokes under fixed conditions.

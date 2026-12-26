# Suction Cups models

The contact model uses SI units. The meshes use millimetres and one Blender unit represents 100 mm. The tool drives the contact geometry while gas pressure and lip forces determine the load response.

## Contact and gas

One Warp lane advances a complete specimen using semi-implicit Euler at 9600 Hz (400 steps per saved interval). A launch advances one output interval across 32 specimens, with no host-side dynamics or synchronization between specimens. A deterministic sector quadrature samples the annular seal at 32 equally spaced angles. The gap at a sample includes translation and the projected tilt times the local lever arm. Positive gap opens the cavity.

* Each sector has a unilateral Kelvin–Voigt law. The current indentation sets a lower bound on deflection. A released sector relaxes exponentially with time constant c/k. A contacting sector carries the nonnegative part of k times indentation minus c times gap rate, weighted by 1/32. The resultant and first moment act on the load. The surface mesh interpolates these sector deflections circumferentially, with axial strain decreasing toward the rigid hub. The radial bulge and bellows cross section are visual approximations.
* The effective chamber volume is A times the depth at zero deflection plus the signed mean gap times A. Depth is bounded for an open cavity. For isothermal gas, absolute pressure is first multiplied by old volume divided by new volume. Pressure then relaxes analytically toward the conductance-weighted ambient and pump reservoirs. Each sector's air entry rate grows as the cube of its open clearance relative to 0.10 mm, with a finite upper bound. The pressure difference times effective area times contact fraction gives the attractive load. The contact fraction is an approximation to pressure loss across a partially open footprint.
* A tangential spring and dashpot are capped by Coulomb friction. The wet tile also has viscous sliding resistance and relaxation of stored shear. The slip counter sums spring return and creep. This solver revision also counts relative motion when the normal load vanishes, so the counter can include travel in free air. Pressure, load and lip deformation are coupled at every substep.

| Scene | Lip radius | Free height | Chamber area | Reference depth | k | c | Seated leak rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| glass, per cup | 38 mm | 39 mm | 3220 mm² | 28 mm | 9200 N/m | 92 N s/m | 0.035/s |
| repair | 20 mm | 20 mm | 1050 mm² | 14 mm | 4200 N/m | 13 N s/m | 0.025/s |
| hook | 38 mm | 24 mm | 3800 mm² | 20 mm | 14000 N/m | 88 N s/m | 0.68/s |

## Scenes and controls

**glass** uses four symmetrically loaded cups on a servo carriage. A 460 × 300 × 7 mm pane at 2500 kg/m³ weighs 2.415 kg. Its horizontal and vertical motion follow the four contact reactions, suction, gravity and a unilateral roller-bed support with friction. Pitch and roll are suppressed by symmetry. The carriage presses, rises, translates 510 mm, sets down and retracts. The regulator targets 19.9 kPa below ambient from 0.99 to 4.71 s, then vents. Only the actuator and valves have prescribed histories. The polished panel uses refractive faces and tinted cut edges.

**repair** uses a 47 g, 156 mm display constrained by its far-edge hinge. Twelve paired adhesive stations use a bilinear normal traction envelope with 0.8 mm peak extension and 4.8 mm failure extension. The maximum previous opening sets the unloading stiffness, so reseating cannot heal the bond. Display angle follows integrated moments from the eccentric suction load, lip forces, gravity, adhesive and hinge spring/damper. Tangential reaction runs along the display through the hinge. The puller pumps to a 16.1 kPa deficit between 0.95 and 3.70 s, then isolates and twists away. Edge clearance admits air and the display closes under load. There is no timed release of the bond or vacuum on this tool.

**hook** starts with a precompressed cup evacuated 19 kPa below ambient. A retracting installation support lowers and slides out, transferring the weight of a filled dispenser to its captive hook. The wet interface creeps as gas enters. The eccentric load rocks the cup and opens an edge. A planar body of 0.76 kg and inertia 0.00445 kg m² integrates normal motion, height and pitch with gravity, lip moment, friction, wall and base collisions. The bottle, bail and hook are treated as a rigidly clamped assembly. The tile face is a continuous plane, the grout relief is cosmetic. The support model samples the base in the plane of motion until the platform clears it laterally. The chamber is passive throughout.

Change actuator paths in driver() and the physical coefficients and reservoir schedules in integrate(). Use a new output directory when changing the solver. Camera paths, materials, procedural fixtures and lighting are independent of the solver.

## Verification and archive

The solver is deterministic, with no random initialization. The renderer uses seed 318 for tile tones and Cycles sampling. Each metrics.json includes source hash, backend versions, assumptions, finite-state, positive volume and absolute pressure checks, plus event frames and scene-specific assertions. The first two lanes are nominal and permanently vented. Thirty additional lanes sweep seated leakage from 75% to 125%. The vented run must keep the pane down, leave the display closed or drop the hook earlier. Check at least the first contact, maximum opening or lift, release, and final rest in a visual review.

states.npz contains scene, fps, fields, states and vented (144 × 52 each), and leak_sweep (30 × 144 × 20). The first 20 columns are named in fields. The last 32 are sector deflections in meters starting along the pitch lever arm. u and z are pane travel and lift for glass, and outward COM distance and vertical coordinate relative to the initial hook center for hook. Pitch is in radians and angular speed in rad/s. For repair, the display uses pitch alone. Drive coordinates are the cup shank reference or jack position. The saved pressure is ambient minus absolute pressure in Pa. Normal and shear forces are per cup. Damage is mean lost secant stiffness. Statistics sample output times, so short impact peaks can be missed.

The model uses illustrative parameters and effective conductances. It omits continuum silicone stresses, detailed gas flow, glass bending, spatially resolved adhesive fracture, fluid motion inside the bottle and out-of-plane rocking. The checks demonstrate internal consistency and sensitivity to venting. They do not establish measured load ratings.

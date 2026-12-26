# Dust transport

All geometry, lighting, material variation and camera paths are procedural. The solver saves particle centers and driver poses. Blender reads those arrays at the original frame times. A subset of particles carries visible strands of lint.

## Keyboard

Both tools start from the same 19,500 grains. A height grid resolves the rounded keycaps, deck and desk at 0.25 mm spacing. Twelve substeps per frame advance frictional contact, drag and an effective settling acceleration of 2,700 mm/s². Each run includes a second trajectory with no tool forcing.

The blower follows four squeezes. With compression fraction s, its approximate displaced volume in cubic millimeters is 17,475 s + 1,337.5 s². The positive volume rate divided by nozzle area and scaled by 0.62 drives an inclined Gaussian jet that spreads along the keyboard. Grains relax toward the flow at a size-dependent rate.

The brush has 1,152 simulated fibers with 12 links each. Damped Verlet prediction and constraints model length, preferred tangent, bending limits and frictional contact. Each grain queries a spatial hash for moving fiber nodes within 1.4 mm. Velocity transfer and a repulsive impulse can lift the grain. The tool does not remove particles from the simulation.

## Cooling module

The vacuum passes over a stationary fan and 47 fins. At each of 12 substeps per video frame, 31,850 grains experience a prescribed flow toward a moving rounded aperture. The film plays at one eighth of physical speed. Gravity and a sampled adhesion threshold resist detachment. Captures require an inward crossing with enough aperture clearance for the grain radius. Only then does the renderer hide the grain. An inactive suction control follows the same motion.

## Scope

The flow fields are one-way approximations. Grains have no mutual collisions and do not load the tools. The height grids omit undercuts and the brush omits mutual fiber contact. Lint is visual geometry. Air speed, drag, adhesion and cleaning rates are illustrative. Counts track aggregates rather than mass.

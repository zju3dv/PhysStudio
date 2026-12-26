# Pressure and deformable shells

## Mechanical model

The chamber and needle solvers use effective length L, mass M and time T. Pressure has units M/(L T²) and the gas inventory Q has units of pressure times volume. A closed membrane experiences a gauge pressure based on Q/V relative to an ambient level of 520. The solver measures volume from oriented faces and checks it against a second signed-volume sum. Elastic links resist stretching more strongly than compression. Edge damping and drag dissipate energy. Warp updates free vertices on the GPU while clamps stay fixed.

| Scene | Vertices | Triangles | Substeps per output interval |
| --- | ---: | ---: | ---: |
| Pack | 15,251 | 30,000 | 64 |
| Balloon | 10,242 | 20,480 | 80 |
| Cushion | 8,181 | 16,000 | 40 |

## Vacuum Packing and cushion

The [chamber solver](engines/solve_chambers.py) uses axial and diagonal links with grid bending resistance. It excludes membrane self-collision. The perimeter holds each sheet against a fixed backing.

**Pack.** Pumping removes 94.3% of the initial gas inventory at the default setting. The solver subtracts the volume of the metal part, estimated by quadrature. As the sheet closes around the large opening, a pressure threshold isolates the gas inside. That pocket then retains its own pressure-volume product. The threshold approximates sealing and omits leakage through fine wrinkles.

**Cushion.** A guided mass of 3.5 M falls under gravity. The membrane projects vertices out of the moving sphere and returns the opposing impulse to the weight. The collision radius is 0.505 L, compared with a visible radius of 0.500 L. A stop limits the descent and a damped lift engages after 3.73 T. The sealed cell retains its gas inventory.

## Needle Puncture

The [needle solver](engines/solve_needle.py) inflates a triangulated shell with its neck clamped. A moving point distributes contact over a small disk. At each output sample, failure requires live contact, reaction above 0.05 force units, indentation above 0.054 L and adjacent stretch at least 2.82. Local strain selects the first tear. The subsequent branch directions and propagation speeds follow prescribed material paths.

Springs stop carrying load as each tear arrives and corresponding faces open on the same clock. Open-shell volume appears as JSON null. Pressure traction relaxes over 0.040 T. Short-range point repulsion reduces self-overlap during recoil, though edge crossings can remain. Gas jets and detailed crack-tip mechanics are outside this model.

A pre-failure image interval spans 1/24 T. The first 22 intervals after failure use 0.284 times this duration and later intervals use 0.72 times it. Read `time` in `states.npz` for the physical clock. The `NO_PIN=1` control retains the fill schedule while removing needle contact.

## Parameters

The default values of `K_SCALE` and `FLOW_SCALE` are 1. `LOAD_MASS` sets the guided weight and `RUPTURE_STRETCH` sets the needle threshold. Exploratory settings can fail checks designed for the default scenes. These parameters have no physical calibration to a particular package or polymer.

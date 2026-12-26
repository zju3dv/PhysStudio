# Pipette models

## Transfer pipette

All lengths are in mm. The tool is vertical in world Z. The tip is at `(pose[0], 0, pose[1])`. The bulb vertices are in local coordinates relative to the tip plus `(0, 0, BULB_Z)`. Read dimensions and the nominal track from `transfer/model.py`. Use the recorded pose when reconstructing a frame.

| Part | Definition |
|---|---|
| Tube | Inner radius 1.00 at the lip and 2.58 at z=39. Outer radius 1.28 at the lip and 2.95 at z=39. Linear taper, then uniform through z=84. Inner and outer half-angles to the axis are 2.320° and 2.452°. |
| Bulb | Mid-surface radius 2.80 at local z=0. Cubic smoothstep to 6.25 at z=6. Cylinder through z=31. Hemisphere to z=37.25. Total length 121.25. |
| Port | First 32 vertices ordered around the seam, starting at +X. Shoulder anchored through z=1. The last 32 faces form a downward-facing, zero-membrane-area integration cap. Use `tri[:-32]` for the visible shell. The last vertex is then unused. |
| Jaws | Face centers at local z=18.5, or 102.5 above the tip. Normals along ±X. Flat from 10.5 through 26.5. Setback per side is `0.32 * max(abs(z-18.5)-8, 0)**2`. Nominal visual width 20 along Y. Contact assumes full Y coverage. |
| Cups | Centers at x=−20.5 and +20.5. Radius 16.1, base z=2.1. Initial levels z=23.0 and 17.3. Mean surface elevation is `BOTTOM + volume/AREA`. Add the corresponding wave displacement. |

The third pose component is the **half-gap**. Prime from f1 to f19 at 4.04, then release from f37 to f69 to 6.65. The tool descends from f16 to f36, lifts from f71 to f93, crosses from f88 to f120 and settles from f110 to f124. Tip elevations are 40, 17.5, 50 and 46. Dispensing starts at f119 with six smooth 13-frame strokes spaced 18 frames apart. The half-gaps at the ends are 5.26, 4.97, 4.72, 4.50, 4.30 and 4.11. Only the path and jaws are prescribed. The solver determines release and impact events.

## Recording contract

- `mesh.npz` contains `rest` (1226 × 3) and `tri` (2448 × 3). Preserve vertex ordering. `run.json` contains the device, clock, field order, Warp version and solver runtime.
- Each `states/NNNN.npz` contains `frame, t, pose, x, v, s, drops, h, w`. Files are replaced atomically. `x` and `v` are bulb-local positions and velocities. `h` and `w` are surface perturbation and vertical velocity on two 65 × 65 grids at 0.525 mm spacing, donor first.
- There are 384 mechanics substeps per recorded interval. Frame zero follows four substeps. Thus `t = (frame + 4/384)/60` in physical seconds and pose samples `motion(frame + 3/384)`. Playback time is `frame/30`. Volume and pressure precede the last vertex update by one substep.
- Each of the 16 drop rows stores `[volume, world_x, world_z, velocity_z, release_s, impact_s]`. An active flight has positive volume and negative impact time. Landed rows remain for accounting. A pendant is still attached and belongs to `s[5]`. Reconstruct the internal height with `column(float(s[2]))`.

| State indices | Quantities in order |
|---|---|
| 0–4 | Bulb volume, gas inventory as equivalent ambient volume, tube liquid, flow rate into tube, gauge pressure |
| 5–8 | Pendant volume, dimensionless neck progress, donor volume, receiver volume |
| 9–12 | Released count, landed count, open gas flag, cumulative net uptake from donor |
| 13–16 | Sum of jaw contact magnitudes in µN, peak principal stretch, minimum membrane area ratio, net vented ambient gas volume |

Volumes are mm³ (µL), flow is mm³/s, pressure is Pa, velocity is mm/s. `FIELDS` in `transfer/model.py` defines the exact names.

## Coupled model and limits

**Solid.** A reduced-order elastic shell represents the flexible molded body. The membrane uses incompressible neo-Hookean plane stress, with a quadratic penalty on changes in discrete curvature. The effective shear modulus times thickness is 440000 µN/mm. The curvature and normal contact coefficients are 235000 and 750000 µN/mm. The nominal mass uses 0.00092 g/mm³ and 0.35 mm thickness. A factor of 40 and a 0.013 g nodal floor stabilize the explicit low-frequency squeeze, with velocity damping 430/s. These tuned parameters approximate compliance. They do not identify a commercial LDPE grade, viscoelastic creep, yield, or calibrated jaw forces. The tube is rigid. Gas volume uses the closed mid-surface as a cavity proxy.

**Gas and liquid.** Each substep sums oriented triangle volumes and assembles their nodal gradients. The isothermal gas pressure follows `101325 * (s[1]/(s[0]+CAP-s[2]) - 1)`. An empty exposed tip vents. Otherwise pressure drives the liquid, and updated gauge pressure times the volume gradient loads the shell. This two-way coupling permits the liquid load to delay rebound. The tube capacity is 1359.09 µL, including 418.06 µL in the cone. The one-dimensional column includes integrated tapered inertance and viscous resistance, a 2 mm equivalent entrance length, quadratic loss, gravity and capillarity. Fluid density is 0.001 g/mm³, effective viscosity 0.012 Pa·s and surface tension 65 mN/m. The model neglects carriage acceleration in the column.

**Wetting and detachment.** The reduced-order wetting law uses a 75° effective angle through the liquid for the upper meniscus. At the exposed outlet it limits flow to discharge, with a Laplace resistance based on the larger of the inner radius and equivalent pendant radius. The outer lip supports the pendant with an empirical factor 0.81, giving a static threshold of 43.16 µL. Capillary-inertial neck growth delays release and leaves 2 µL on the lip at pinch-off. The pinned boundary excludes air ingestion through a filled tip. No dynamic contact-line hysteresis, wall film, resolved neck topology or satellite drops are simulated. The hold result depends on this boundary condition.

**Flight and baths.** Detached drops follow vertical ballistic motion and deposit volume and a fraction of impact momentum at the receiver. Both cups use linear dispersive gravity-capillary waves with effective depth 1.3 mm. Donor forcing includes immersion velocity times the local outer cross-section. The mean level follows the liquid ledger and omits the static immersed-tool displacement. Zero-mean forcing separates wave shape from volume. The simulation does not resolve full three-dimensional flow or splash breakup.

## Four-channel rack and glass slide

The kernels use mm, g, s, micro-Newtons and Pa. One cubic millimeter equals one microliter. The density is 0.001 g/mm³, gravity is 9810 mm/s² and the liquid surface tension is 52 mN/m. Each interval contains 80 steps of 1/9600 s. Float32 time integration runs on the chosen Warp device. Python generates prescribed actuator boundary conditions, orchestrates launches and saves samples. These are reduced, dissipative models for a specific bench setup. Material coefficients, contact mobilities, loss factors and optical properties are illustrative. The sequences have no experimental calibration or general-purpose three-dimensional flow solver.

## wells

Four 9 mm pitch tapered tips aspirate from four isolated, dyed compartments and translate together to the front row of a clear 12-well plate. The receiving wells start with 1.12 mm of colorless buffer. The two other rows are dry. The boundary inputs are vertical motion, carriage translation and four piston volume strokes. Only the actuator trajectories are prescribed.

Each Warp lane in `channels.py` advances a separate pneumatic and liquid circuit. With liquid volume V and piston displacement S, the trapped air volume is 265 + S − V in microliters. The isothermal pressure drives the liquid column against hydrostatic head, the meniscus pressure jump, entrance loss and Poiseuille resistance. Inertia and viscous resistance integrate the area variation through the tapered bore. A semi-implicit scalar update includes gas stiffness. The dry outlet permits outward flow only. There is no leakage through the pinned meniscus.

A pendant accumulates the outgoing flux. Once its weight exceeds the corrected Tate support, the kernel integrates the excess load on a capillary-inertial timescale. A detached parcel leaves 0.85 uL at the lip. Its initial speed depends on the computed discharge. Gravity advances it to contact with the instantaneous well center height. The receiver gets the parcel volume and a damped impulse. The first two axisymmetric Neumann modes of each well and the first of each donor evolve with dispersion ω² = (g k + γ k³ / ρ) tanh(k d). The renderer evaluates their radial J0 profiles. Mean heights follow each volume ledger. Donor displacement drives a local mode only.

The detached parcels have no aerodynamic drag or lateral motion. The prescribed head is aligned and at rest horizontally during release. The pendant's surface uses an approximate cap or volume-normalized ligament. Receiver mixing is instantaneous, including a switch to the lane dye at the first impact. The renderer adds a small static wall meniscus. Splash fragments and three-dimensional circulation are unresolved. The eight parcel slots per lane are sufficient for this actuator range.

## bridge

A positive-displacement glass capillary supplies two strokes, 4.55 and 4.40 uL, above two sites 3.58 mm apart. A pinned spherical cap first touches the slide when its computed height reaches the gap during dispensing. The sequence then uses three regimes in `capillary.py`.

1. **Attached bridge**. A moving axial mesh has 33 circular rings, with the upper radius pinned to 0.475 mm. The reduced energy is γ times the lateral frustum area minus γ cos(44°) times the wetted area, plus gravity evaluated at cell midpoints. The kernel differentiates frustum areas and volumes, projects the overdamped descent onto the prescribed volume using a pressure multiplier, and corrects the residual along the volume gradient. The bottom radius moves under the Young boundary force. At a neck radius below 0.068 mm the solver partitions the volume at the thinnest interior ring. The upper residue stays on the tip and joins the next stroke.
2. **Separated drops**. After pinch-off a sessile spherical cap represents the rapidly relaxed lower fragment. Its footprint evolves under a frictional Young law, da/dt = 12 [cos(44°) − cos(θ)] mm/s, with θ reconstructed from volume and radius. The post-break shape change neglects free recoil and satellites. The last two footprints trigger coalescence on contact.
3. **Joined surface**. A 121 × 121 height grid at 0.08 mm spacing is initialized from the two caps. The Warp stencil computes pressure from nonlinear graph curvature, gravity and a short-range wetting potential. The normalized energy density is √(1 + |∇h|²) − 1 + ρgh²/(2γ) + (1 − cos(44°))(1 − exp(−h/0.066)). Descent uses mobility 13.5 mm²/s, subtracts the mean wet-cell pressure, clips negative heights and projects onto the combined volume every step. This is a globally volume-constrained shape relaxation. It omits local momentum transport, overhangs and fluid mixing. The first joined sample is projected once at the first saved contact frame. Later samples use 80 steps each. CUDA replays blocks of ten steps through a graph.

The optical reconstruction clips the smoothed height grid at 0.027 mm and extrapolates the contact line to the glass. The microscope slide, stage, markings, glass bore, lighting and camera are independent of the fluid solver. Optical shadow transmission, disabled caustics, clearances at dielectric interfaces and subcell rim filtering are rendering approximations. Volume checks refer to the simulated state.

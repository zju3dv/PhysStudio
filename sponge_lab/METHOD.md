# Porous pad models

## Spill recovery

This is an original reduced forward model. Lengths use centimeters, volumes use milliliters and time uses seconds.

* A 21 by 17 by 9 material lattice has axial and diagonal damped springs, a compressible rest metric under axial loading, a soft transverse restoring term and finite-area end constraints. Exposed edges are free to bulge around the contact patches. The rig prescribes the sweep, lift and end compression. The vertical bounds press the pad against the table. Warp advances the lattice at 576 Hz with semi-implicit Euler integration. The render skin interpolates this field in rest coordinates.
* The film has 0.07 cm cells. A moving contact footprint transfers the removable height with a first-order uptake law, using the actual minimum pad height to gate contact. The pad uses one stored-water reservoir. Its retention falls with the integrated volume of the deformed cells. Drainage relaxes toward that limit at 16 per second. Five outlets split the flux, accumulate subthreshold drops and feed gravity-driven parcels. Liquid collected at the changing waterline goes into the beaker. The audit log measures table, stored, airborne and collected water each frame.
* The surface reconstruction blends distances to moving parcels, connecting neighboring samples along high-flux rivulets. A 0.375 mm grid with surface nets and short relaxation joins the falling water and the meniscus. Damped waves respond to the arrival history. The foam's streak of wet color and changing specular sheen are driven by stored water. Voronoi and noise bump shading represent pores. Cycles uses dielectric refraction and light-path absorption in the water.
* The model prescribes motion and uses reduced contact, drainage and capillary thresholds. It omits a pore-resolved flow solve, full fluid feedback on the gripper and Navier–Stokes dynamics in the beaker. The volume audit applies to solver reservoirs and parcels. The wave dressing, reconstructed surfaces and optical wetting treatment are visual approximations.

## Immersion and rollers

**Soak.** A 10 × 8 × 4 cm pad bonded to a metal platen descends into 326 mL of water. The platen pushes the pad against the bottom of a shallow glass tank. The smallest thickness is 0.80 cm. The camera descends for a side view of compression, the bubbles and the moving waterline, then follows the recovering pad out of the bath. Water in the pad peaks at 168.255 mL at frame 134. In the last frame the tank holds 199.266 mL, the pad holds 126.700 mL and 0.034 mL remains in flight.

**Roller.** Two opposed 2.35 cm radius rubber rolls turn as a 13 × 6 × 4 cm wet pad moves into the 1.08 cm gap. Entry-side runoff follows the lower roll and drops into a shallow tray. The pad starts with 224.913 mL and leaves with 55.621 mL. The tray starts with an 8 mL film and collects another 169.292 mL. The last material column recovers to within 0.001 cm of the initial thickness before the shot ends.

## Model and interpretation

Both scenes use 41 × 25 coupled vertical material columns. NVIDIA Warp 1.6.2 integrates thickness and velocity at 576 Hz. A nonlinear elastic restoring force, local damping and neighbor coupling act before projection onto the floor or roll gap. The drive path and no-slip feed are prescribed. The reaction stored in the ledger uses the projection correction and an effective inertia coefficient. Its force scale is illustrative and has no experimental calibration.

NumPy advances the water state at 192 Hz. Each column has a pore capacity, permeability, local saturation and uptake or outflow. Rebound increases intake when immersed. Loss of water contact lowers the capillary retention limit. The roll case routes pressure-driven outflow through six competing outlets near the upstream face. The liquid solver integrates gravity, one-sided contact with the lower cylindrical surface, impact times and the receiving bath. The waterline includes the displaced pad volume. Both mass audits cover the basin, column storage, pending outlet water and airborne parcels.

Blender 4.2.9 Cycles traces each frame on OptiX with 48 samples. Rest-space noise, Voronoi pore shading and saturation-dependent color and roughness stay attached to the deforming pad. An interpolated skin adds slight lateral bulging. The streams use a blended-distance surface mesh. Meniscus waves use waterline changes and impact impulses. Air bubbles are visual samples tied to the estimated gas displacement. Splash shape, the small lateral bulge, the volume of meshes and optical wetting are approximations. The reduced solver does not resolve individual pores, a complete 3D fluid field, chemical wetting or fluid feedback on the drive.

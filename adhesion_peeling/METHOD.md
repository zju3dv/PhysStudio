# Adhesion and Peeling models

The film and tape use `solve.py`. The label uses `solve_label.py` with a finer time step. Each script contains the three scene names. Use the [presets](presets.json) to select the source revision that produced each recording.

## Experiments

* **protector** models 142 × 64 mm of transparent sheet with a released corner over a planar glass face. The moving tweezers hold four nodes on the pull tab. Their pose is the sole lift boundary condition. The narrow, bright PET wetting boundary follows the interpolated contact state. The rigid phone, OLED wallpaper and hardware are visual geometry.
* **tape** starts with 368 × 40 mm of packing tape. The first portion adheres to the carton. A short arc over the pressure wheel and an internal common tangent lead to an adhesive winding on the 47 mm supply roll. Its moving attachment points rotate with the support. The feed drive advances at 99.2% of the carriage travel measured at the nominal radius. Strand tension and separation break outer-layer bonds. Released sites can adhere to the carton when the 13 mm wheel compresses the tape against it. The dispenser travels 218 mm. The clip ends with the tape still attached to its supply. There is no cutting step.
* **label** starts a 118 × 82 mm paper label tangent to a bottle after a short attached arc. A 14 mm compliant roller sweeps around the 41 mm support. Moisture-like local excess length near one edge, variable tack and a residual tip curvature introduce localized corrugation and edge lift. At the end, a narrow free margin remains. The renderer rotates solver coordinates (x,y,z) to (x,−z,y) to place the bottle axis upright. The citrus print is an original procedural texture in material coordinates.

## Model

Positions are in mm, time in seconds, and gravitational acceleration is 9810 mm/s². The renderer uses one Blender unit per mm. A unit inverse mass is assigned to every free sample. Pinned samples have inverse mass zero. The algorithm uses damped position-based dynamics. In each substep it predicts positions, projects 18 colored constraint sweeps, and reconstructs velocities by finite differences. The graph of kernel launches is captured on CUDA. Frames use 34, 36 and 72 substeps respectively, with four setup frames for equilibration. The spatial seed is 821.

The sheet uses axial length edges, both diagonal families for shear and second differences for bending. The latter penalize xᵢ − 2xⱼ + xₖ − c n in a three-sample stencil where c is the tip's residual bend and n is its cross-sectional normal. Each stencil distributes its correction by inverse mass and squared gradient norm. This is a discrete flexural approximation. Like the underlying edge projections, stiffness depends on mesh, time step and sweep count. The colored projection pattern follows the existing PhysStudio paper_lab/tissue_solve.py design. Moving mixed-mode interfaces and roller transfer are implemented here.

At each bonded node, d is displacement from its reference site and n the support normal. Define positive opening h = max(0,d·n) and slip s = d − (d·n)n. The maximum normalized opening r accumulates the historical peak of sqrt(h² + 0.17|s|²)/δ. Each site has its own onset δ. Damage is zero until r exceeds one and then grows as min(1,1.5(r−1)/r). The projected cohesive correction is proportional to (1−damage)(h n + 0.6s). This gives a bilinear normal envelope and irreversible loss of stiffness on unloading. Failure at r = 3 consumes that interface. A winding site retains this history until it forms a **new** carton interface.

Unilateral projections prevent penetration of the supporting plane, rigid supply cylinder and bottle. A moving roller projects the sheet outward before support contact. A free site acquires a new bond only when roller compression exceeds 0.0001 mm and support clearance is below 0.055 mm in the same sweep. Neither failure nor contact uses a prescribed front trajectory. The small nominal nip interference approximates compression of the roller skin. No calibrated force, traction, thermal effects, roll radius depletion, sheet self-contact or feedback to actuators are modeled. The narrow carton seam is bridged by the planar support. Subdivision, edge highlights and visual gauge are render treatments.

## Data and checks

states.npz contains xyz, drive, bond, pressure, damage and front for each output frame, plus material coordinates u,v and the initial cohesive thresholds. Bond codes are −1 spent, 0 free, 1 fixed support and 2 winding. Front stores counts of outgoing grid edges crossing between distinct interfaces, merging spent and free states. Pressure is accumulated roller projection distance in mm, a contact proxy. The material area quadrature uses half weights on boundaries and quarter weights on corners. metrics.json records per-frame fixed and winding areas, front counts, strain statistics, minimum support gap and the solver source digest. `verify_states.py` checks the stored state, interface history, support clearance and presence of roller contact at newly captured sites.

For a separate weak-adhesion run, append `--strength 0.7` to the selected solver command. Use `--bend 0.5` to reduce flexural stiffness. Use `--tack 0` to suppress adhesive forces and new pickup while retaining initial bond flags until failure. These are independent controls. Use a fresh output directory for each run. Numerical checks on area change and retained winding are specific to the default parameters.

### Measured GPU results

These results use the default parameters and all 144 samples. The first two rows use the 34 and 36 substep configurations. Absolute axial engineering strain is computed from edge length divided by grid pitch, including the local label excess length.

| Scene | Attached area, frame 0 → 143 (mm²) | 99th percentile absolute axial strain | Observation |
| --- | ---: | ---: | --- |
| Protector | 9023 → 0 | 3.26% | Last bond releases at frame 118. |
| Tape | 968 → 9620 | 1.94% | Winding decreases monotonically from 9620 to 1872 mm². |
| Label | 2209 → 8871 | 5.05% | About 91.7% of the material area is captured at the end. |

Minimum support gaps across the saved samples were zero for the flat supports and −0.000004 mm at the cylindrical support within floating point precision. The diagnostics are numerical and geometric checks. Experimental force calibration would require additional measurements.

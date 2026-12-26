# Paper motion and appearance

## Airplane

One 210 × 297 mm sheet has 20 shared vertices and 18 triangles. Seven coordinates describe two corner folds, two secondary folds, the half-angle of the spine and two outward wing rotations. Each crease has its own inertia, gravity torque, damped spring, pressing schedule and angular stop. A semi-implicit update runs at 960 Hz. Earlier folds lock as later ones turn. The surface is reconstructed from these angles at 24 Hz.

The solver uses an areal density of 80 g/m² and zero sheet thickness. The renderer adds a small visual separation between layers. Prescribed fold axes omit free bending, frictional layer slip, general contact and aerodynamics.

## Tear

Two 45 × 16 grids share an irregular welded seam. The upper grips lift and separate the sides. Each frame has 20 substeps, each with seven passes over bending, axial and diagonal distances and weld constraints. A tip accumulates opening above 0.025 mm against a spatially varying resistance scaled by 0.048. A released bond exposes the next tip. The table provides unilateral contact and tangential friction.

## Tissue

A 196 × 196 mm sheet has two 49 × 25 grids. Twenty vertices follow grippers. After 20 settling frames the grippers withdraw the sheet from a rounded slot in the lid, then move apart. The solver uses 48 substeps and 13 projection passes per substep. Signed distance to the lid drives contact corrections. Positive tensile opening at the seam determines release. The carton and grippers follow fixed geometry and motion.

Both tear paths are seeded. Release timing follows the loads. Neither model handles arbitrary crack nucleation or full sheet self-contact. The parameters illustrate qualitative behavior.

## Appearance and assets

Warp traces a thin-lens camera, area light shadows and approximate ambient visibility. Printed stripes, fraying, embossing and props are procedural. Five CC0 maps are shared across the three scenes. The [checksums](surface/checksums.txt) cover the exact files used.

- [Wood Table 001](https://polyhaven.com/a/wood_table_001) by Dimitrios Savva and Rico Cilliers supplies the 4K diffuse, 2K GL normal and 2K roughness maps. The last two files use the shorter names `wood_nor.jpg` and `wood_rough.jpg`. See the [Poly Haven license](https://polyhaven.com/license).
- [Paper 001](https://ambientcg.com/view?id=Paper001) from ambientCG supplies 2K GL normals and displacement. See the [ambientCG license](https://docs.ambientcg.com/license/).

# Dynamic Duo

This is an independent implementation of [A Dynamic Duo of Finite Elements
and Material Points](https://xuan-li.github.io/pdf/publications/li2024dynamicduo.pdf)
by Xuan Li, Minchen Li, Xuchen Han, Huamin Wang, Yin Yang and Chenfanfu
Jiang, SIGGRAPH 2024. See the [publication](https://doi.org/10.1145/3641519.3657449)
and [reference film](https://www.youtube.com/watch?v=qSDfoOZwFpo).
PhysStudio generates the meshes, fabric prints, materials, lights, camera
paths and recordings procedurally.

## Scenes and reference scale

The three experiments use the time steps in §5.2. All positions are in
metres, time is in seconds, and +Z is up. The movies play in slow motion.

| Shot | Reference | Coupling step | MPM step | Substeps | Simulated points | Solid vertices | Paper points / vertices |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Honey on fabric | Figs. 1, 6 | 2 ms | 10 µs | 200 | 399,438 per strip | 9,715 per strip | 1.19 M / 29.2 k |
| Colored sand | Fig. 9 | 2 ms | 20 µs | 100 | 49,010 | 1,609 | 5.57 M / 38.4 k |
| Bronze launch | Fig. 4 | 2 ms | 50 µs | 40 | 379,953 | 308 | 3.12 M / 10.2 k |

The three honey recordings total 1,198,314 material points and 29,145
vertices. The paper gives one count for Honey. Its division between
the strips is unspecified. Each strip runs independently here. The sand and
boat have coarser spatial discretizations than the paper. Particle counts
are physical degrees of sampling before any optical processing. The paper
does not specify all dimensions, material constants, friction values or
scene lighting. Values in `presets.json`, `scenes.py` and `bearing.py`
are choices for this reconstruction. GPU atomic operations permit small
differences between runs.

### Honey on chintz

The feed releases a 2.75:1 elliptical ribbon at 1.15 m/s for 1.1 s over a
0.40 × 0.18 m textile inclined 17°. Small tabs at its four corners hold
the cloth. A 2.3 mm grid carries eight samples per initially filled cell.
The density is 1,400 kg/m³, viscosity 72 Pa s, and bulk modulus 200 kPa.
The macro shot follows the middle trial. The comparison changes only
the cloth contact coefficient. From left to right it uses purple (1.1),
periwinkle (0.44) and mint (0.045). The plateaus and folds form in the
simulation. No spatial deformation is applied to the honey after meshing.
The low-friction ribbon passes the end of the cloth and coils at the
downstream limit of the finite domain. The outlet wall affects its final
pile. The comparison only covers 0.3 s of settling after the inlet closes.

### Colored sand

The initial column falls onto a 0.42 m checked cloth. Eight openings are
cut directly in the triangle connectivity. Topology checks reject touching
rims and disconnected components. Four corner tabs rise between 0.054 and
0.825 s. At 1.16 s, one tab loses its position constraint and falls under
gravity and contact forces. The only motion prescribed is that of held tabs.
The pile uses a 6.6 mm grid, a 24° internal friction angle, density
1,600 kg/m³, Young's modulus 200 kPa and Poisson ratio 0.25.

The sampler in `sand_audit.py` tracks stable point indices through moving
virtual caps at each opening and curtains along the outer rim. It also
reports a more conservative count below the entire cloth. The caps may
fold, and linear interpolation between snapshots can miss crossings.
The stored total determinant J grows in dilute streams. The sand model
uses the return-mapped elastic deformation for stress. Estimate mass from
point counts and the reference mass. The diagnostic J sum cannot be
interpreted as packed sand volume. The final spill is narrower than in
the paper and part of the charge stays in the cloth.

### Bronze launch

The bronze hull carries a free four-bladed propeller on a shaft. A balanced
force couple drives the propeller. The hull receives the resulting thrust
through journal contact. See [Propeller and bearing](#propeller-and-bearing) for geometry, drive,
contact approximations, impulse accounting, wake and travel. The full-tank
view and the moving camera use the same 240 states over 1.912 s.
The extended take spans 10 s at 24 fps. The hull travels 1.87 lengths.
As power falls, the camera rises behind the stern to show the wake.
Near the waterline, frames 134–164 of the tracking shot use a deeper
light path budget to capture internal reflections under the bow.
`simulate_bearing.py` selects this model.

## Algorithm and implementation

1. **Coupled step, Algorithm 1 and Eqs. 7–8.** `fem.py` passes the particle
   mass multiplied by $2N/(N+1)$ to the implicit solve. With $y=x^n+h v^n+h^2 g$,
   it minimizes the mass-weighted squared distance to $y$ divided by
   $2h^2$, plus solid energy and frictional contact potentials. Particle
   elasticity enters the explicit step. Previous feasible positions seed
   IPC. The inertial target comes from the current internal state.
2. **Solid solver.** `fem_ipc.cpp` uses double precision, swept bounding
   boxes, contact barriers on the distance to triangles minus the particle
   radius $r=\Delta x/\sqrt[3]{\mathrm{ppc}}$, and a smooth friction
   potential with lagged normals and loads. A shell has ARAP membrane
   energy and dihedral bending. The sand scene activates vertex–face and
   edge–edge shell self-contact during lifting. Contact with the ground
   uses unilateral constraints. The boat uses two coupled 12-DOF affine
   bodies and analytic bearing proxies in `fem_multi.cpp`.
3. **Newton solve, §4.2.** Eliminate 3 × 3 particle blocks by Schur
   complement. A block Jacobi PCG solver advances the reduced system.
   `pcg.cu` accelerates large shell solves with a CUDA graph. Eigen and
   C++ handle assembly, continuous collision detection, backtracking and
   particle refinement. The normal curvature is positive semidefinite
   with a cap of one million times the inertial diagonal in the linear
   solve. The barrier forces are evaluated directly. Once the solid
   meets its displacement-over-step tolerance, hold it fixed and optimize
   each particle independently. The boat includes an extra joint impulse
   test. Evaluate equal and opposite reactions at the resulting state.
4. **MPM step, Eqs. 9–13.** `mpm.py` uses Warp CUDA kernels with 32-bit
   floats and quadratic B-splines over 27 grid nodes. The physical mass is
   restored. Each explicit symplectic Euler substep transfers momentum,
   APIC affine motion, stress, normal and tangential contact forces and
   interface velocity. The contact loads stay on their material points
   over N substeps. Project each grid node's current relative slip and
   clamp its change by the tangential impulse budget. G2P then advances
   velocity, positions and constitutive state. Grid walls also enforce
   unilateral contact. The liquid stress is
   $\tau=J[K(J-1)I+\eta(C+C^T)]$ with $d\log J/dt=\mathrm{tr}(C)$.
   Sand uses Hencky elasticity and a constant-angle Drucker–Prager
   return. These are particular choices within the paper's material
   families.
5. **Visible state, §4.4.** Sampled files keep `x_internal` (advanced
   material points), `xhat` (the feasible implicit positions), and `x`
   (the display positions clipped along the CCD path from `xhat`).
   Rendering never feeds back into dynamics. Small residual internal
   penetrations are possible. Grid friction clamping can change the
   net impulse after the balanced implicit force evaluation.

### Rendering

Blender 4.0.2 uses Cycles, OptiX, AgX and area lights. The fluid renderer
in `surface.py` deposits volume on a fixed world lattice, filters density,
constructs quads with surface nets and smooths them with alternating
Laplacian passes. This can merge thin gaps or soften very fine features.
The macro uses a dielectric IOR of 1.472, amber volume absorption, shaped
reflections and procedural floral cloth. Water uses IOR 1.333. Both
materials have a separate transmissive treatment for shadow rays.

Each sand point carries 54 paired, centroid-preserving optical samples
with stable pigment IDs. Neighbor density and local cloth clearance limit
sample spread. The 6.2 ms shutter uses point velocity. Cycles intersects
2,646,540 spheres per frame. These samples follow the 49,010 calculated
trajectories. The render budgets are 64, 52, 48 and 64 samples per pixel
for macro, comparison, sand and launch, with adaptive sampling and denoising.
No title cards, original reference frames, generated motion or interpolation
are included in the films.

## Propeller and bearing

This experiment follows [Li et al., Figure 4](https://xuan-li.github.io/pdf/publications/li2024dynamicduo.pdf).
The open hull, shaft and retaining collars form one affine body. The
four-bladed propeller and its bored sleeve form a second affine body.
The solver advances 24 generalized coordinates together with particle
contacts. Both bodies start at rest. Gravity, water pressure and contact
determine their translation, rotation and trim.

The 0.37 m hull moves in a 1.50 m tank. Of the 1.10 kg hull and shaft
mass, 0.25 kg is distributed across nine vertices of the aft floor. The
remaining mass follows triangle area. The 0.175 kg propeller
has a 41 mm radius. The journal center starts 12 mm aft of the transom
and 55 mm below the keel. A curved elbow joins the horizontal shaft to
its vertical support. These dimensions and mass distributions are specific
to this scene. The paper supplies the method and reference motion.

### Drive

An external motor applies a force couple at the aft cross-section of the
sleeve. Let $r_i$ denote the position of a ring vertex relative to the ring
centroid and $a$ the current unit normal of that section. With
$u_i = a \times r_i$, the vertex load is

$$
f_i = T\,u_i / \sum_j \lVert u_j\rVert^2 .
$$

The forces sum to zero and deliver an axial moment $T$. The motor supplies
external angular momentum, as in the paper's rotating force field. The hull
receives thrust through the bearing. Its only other loads during the
recording are gravity and water contact. A linear torque-speed curve uses
the measured relative angular velocity from the previous coupled step.
The stall torque ramps up smoothly to 0.74 N m between 0.05 and 0.20 s.
A cubic smoothstep reduces the stall torque to zero between 1.32 and
1.64 s. Throughout the drive and coast, the motor subtracts 0.010 N m per rad/s of relative spin. The recorded
rotation count comes from unwrapping the relative orientation of the bodies.

### Journal and fluid contact

The 5 mm radius journal fits inside a 12-sided bore with a 5.5 mm apothem.
Two collars restrain axial motion. The initial radial and axial clearances
are 0.5 mm and the barrier activates below 0.3 mm. The implicit solver uses
an analytic cylindrical shaft, the supporting lines of the bore at both
ends, and conservative retaining planes. These contact proxies approximate
the machined surfaces. The bearing friction coefficient is 0.008 and the
normal barrier stiffness is 300 kN/m per ring. The contact constraints
permit free spin and small relative translations and tilts. The two
bodies share no vertices. Water contacts the triangle
meshes, including the support, hub and blades.

The bearing model omits general hull-to-blade collision handling. The
driver checks conservative separation bounds for every blade triangle at
each step. The audit also measures the sleeve clearance directly from the
saved meshes. Tank walls constrain the MPM grid. The affine bodies have
floor contact only, so the driver records their clearance to all six walls.
The particle fill excludes the hull interior and a clearance around the
wetted surfaces. The initial gaps around moving parts relax as water enters.

### Integration and checks

Each 2 ms implicit coupling step supplies loads to 40 explicit water steps
of 50 µs. The time steps match the paper. Both the hull discretization and
water grid are coarser. The model has 308 solid vertices, 538 triangles and
379,953 material points. The grid spacing is 10 mm, with four particles per
cell on average in the initial fill. The particle contact radius is
$10 / \sqrt[3]{4}$ mm. The model uses quadratic B-splines, APIC transfers,
J-based water with a 125 kPa bulk modulus and no material viscosity.
Grid transfers introduce numerical damping. Refining the grid changes the
resistance, wake and trim.

After solving for the bodies and particles together, the solver refines
particle contact with the bodies temporarily fixed. If the resulting
change in joint linear momentum disagrees with the external impulse by
more than 0.000060 N s, the solver resumes the coupled iterations.
Both the nodal and particle velocity tolerances are 0.005 m/s.
The driver separately compares total body momentum with the
accumulated impulse from gravity, water and the motor at every step.
This check assumes the hull and rotor remain clear of the tank floor.

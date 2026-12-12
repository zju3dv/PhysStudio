# Dynamic Duo validation

Tests used Linux, an RTX 3090, Warp 1.6.2, CUDA Toolkit 11.8, Eigen,
Blender 4.0.2 with OptiX, and FFmpeg. GPU reductions and denoising can
produce small differences between runs.

## Public pipeline

All three launcher presets ran at their full physics resolution for the
first three saved samples of each shot, with 320 × 180 rendering and full
H.264 decoding. Both honey shots and both boat cameras were tested.
The initial static geometry and sampling times matched the full recordings.

| Preset | Largest absolute material-point coordinate difference over the prefix | Largest absolute solid coordinate difference |
| --- | ---: | ---: |
| Honey, all three strips | 0.142 µm | 0 |
| Sand | 1.714 µm | 0 |
| Boat | 0.120 µm | 2.95 × 10⁻¹⁴ m |

For each of the five simulations, a second test restored the middle
sample with one extra step in the log. The last particle coordinates
differed from the uninterrupted test by at most 0.623 µm. All three
procedural texture files matched the original hashes.

Rendering four saved states at 1920 × 1080 gave the following absolute
8-bit RGB differences against the original PNGs. Frame indices start at zero.

| Shot | Frame | Mean | Maximum |
| --- | ---: | ---: | ---: |
| Honey close-up | 89 | 0.0494 | 11 |
| Friction comparison | 108 | 0.0280 | 2 |
| Colored Sand | 74 | 0.0490 | 2 |
| Bronze Launch | 154 | 0.0303 | 4 |

## Full recordings

The gallery videos come from the reviewed full simulations. The release
checks compared all effective physics presets to those recordings and
audited their logs and solver snapshots. The three honey strips used 700
coupled steps each, sand used 1,080 and the launch used 956. All 4,136
steps met the solver convergence checks. No sample recorded escaped
particles or inversions.

The original honey recordings used a reconstructed APIC state to resume
late in the pour. The maximum particle deviation across the overlapping
samples was 4.36 µm. The public driver stores the affine state and log
volume at every sample. Fresh runs start at the inlet and integrate the
whole interval. The [method notes](METHOD.md) give the spatial resolution
and the distinctions between physics, surface reconstruction and optical
grain sampling.

The sand audit measured outward crossings at all eight openings and
3,225 distinct material points crossing the outer rim after release.
These are sampled crossing estimates. The boat advanced 0.691 m.
The independent rotor phase check found zero ambiguous samples and a
maximum advance of 24.92° or less per sample. The peak per-step linear
impulse discrepancy was 5.99 × 10⁻⁵ N s.

## Solver checks

Run these commands from the repository root with a visible CUDA device.
Choose fresh JSON paths for repeat tests.

```bash
mkdir -p outputs/duo_checks
python -m dynamic_duo.fem_checks
python -m dynamic_duo.fem_multi_checks
python -m dynamic_duo.mpm_checks --output outputs/duo_checks/mpm.json
python -m dynamic_duo.coupling_checks outputs/duo_checks/coupling.json
python -m dynamic_duo.bearing_checks --output outputs/duo_checks/bearing.json
```

The checks cover shell and particle contact, self-contact, affine bodies,
bearing clearance, motor balance, APIC transfers, material response,
impact and conveyor friction. For 40, 100 and 200 MPM substeps the mass
correction reduced the single-point impact discrepancy from 0.584–0.596 mm
to 3.89–5.12 nm.

For complete default runs, compare the CPU and CUDA linear solvers on a
saved honey contact state and check the recorded launch. Set `DUO_ARCH`
to the target architecture for the standalone PCG check (default `sm_86`).

```bash
python -m dynamic_duo.pcg_checks outputs/dynamic_duo/honey/mid 12
python -m dynamic_duo.bearing_checks --run outputs/dynamic_duo/boat/boat --output outputs/duo_checks/launch.json
```

The largest shell coordinate difference between CPU and CUDA PCG was
7.64 × 10⁻¹¹ m in this test.

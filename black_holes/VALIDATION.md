# Black Holes validation

Run the checks on a Linux CUDA host with the dependencies in the
[run guide](README.md).

```bash
python -m black_holes.checks outputs/lens_checks --gpu 0
```

The command compiles the same CUDA tracer used for rendering and writes
`checks.json`. It needs no galaxy cache or video inputs.

| Test | Result on RTX 3090 |
| --- | --- |
| Shadow boundary, observer distances 28 and 77 | Relative error of the sampled critical impact parameter below 2.71e-7 at the default step |
| Escaping rays | Largest angular difference below 3.72e-5 radians over eight probes per camera against the 0.036 step reference |
| Disk advection | Maximum absolute sine mode error below 1.11e-5 at times −646, 0 and 156 |
| Orbit | Separation 46, phase increments consistent with physical time, maximum absolute mass-weighted position sum below 4e-15 |
| Camera | The optical axis points toward the galaxy at frame 96 |

The boundary sweep samples 2,401 rays at intervals of 0.0000025.
Its accuracy estimate is limited by this spacing and single precision.
The optical comparisons apply to the single lens. The binary test checks
the orbit, with no accuracy claim for a binary spacetime.

## Replay

Each public launcher preset produced a five-frame, 320 × 180 H.264 preview
at 24 fps with the default 16 rays per pixel. The 696 full trajectory
samples across the three shots matched the recordings, as did the initial
emission maps, galaxy and star panorama.

The following zero-based frames were replayed at 1920 × 1080. All 18
JPEGs matched the original recordings byte for byte on the tested machine.

| Shot | Frame indices |
| --- | --- |
| The Last Orbit | 0, 96, 158, 191, 209, 215 |
| Einstein Crossing | 0, 96, 158, 191 |
| Mutual Eclipse | 0, 96, 158, 191, 222, 268, 279, 287 |

The gallery uses full-length 720p encodings of the original films. See
[gallery checks](../VALIDATION.md#gallery-encoding) for compression measurements.

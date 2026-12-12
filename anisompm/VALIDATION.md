# AnisoMPM validation

## Numerical checks

```bash
python -m anisompm.checks outputs/anisompm_checks --gpu 0
```

The test compares Warp stresses against central differences of the energy and evaluates the driving force independently using a polar rotation and symmetric eigensolve. Across 76 states covering all four materials, the maximum stress error divided by shear modulus was 2.95e-6. The maximum force error divided by `max(1, phi)` was 4.77e-6. Rotation, compression, history and saturation checks passed. The maximum errors in the cubic grid Laplacian of constant and quadratic fields were 3.88e-7 and 6.20e-6 in grid units.

## Launcher and replay

On Linux with an RTX 3090, Python 3.10, Warp 1.6.2 and Blender 4.2.9, each preset completed the full pipeline with `--frames 4 --width 320` at its original particle count and timestep. Both the online and offline mesh installers passed SHA-256 checks. The three rest assets, the orange surface connectivity and the vesicle data matched the production inputs byte for byte. Resuming Beef at sample 12 produced a maximum position difference of 1.20e-7 through sample 15.

For a separate replay test, we rebuilt the fracture histories from all 515 saved production states. All particle fields checked were finite, damage never decreased, and no inverted particles were recorded. The first-failure tables and edge counts matched exactly.

| Scene | States | Final failed edges | Minimum determinant | Replayed sample numbers |
| --- | ---: | ---: | ---: | --- |
| Dongpo Pork | 209 | 41,911 | 0.3183 | 144, 226, 322, 352 |
| Beef | 145 | 59,098 | 0.0678 | 12, 78, 97, 131 |
| Orange Slice | 161 | 4,779 | 0.8502 | 0, 37, 66, 119 |

All twelve reconstructed meshes matched the production arrays exactly. No sampled mesh had an open or unbalanced edge. Re-rendering the same samples at 1920 × 1080 changed RGB values by at most one 8-bit level, with a mean absolute difference below 0.0001 per frame. Fresh simulations can differ slightly because GPU atomic sums depend on execution order.

## Gallery

The three H.264 previews preserve every timestamp at 24 fps. SSIM compares the 720p clips with Lanczos reductions of the 1080p masters.

| Scene | Frames | Bytes | Mean SSIM |
| --- | ---: | ---: | ---: |
| Dongpo Pork | 209 | 2,725,132 | 0.989751 |
| Beef | 120 | 1,938,001 | 0.989384 |
| Orange Slice | 120 | 2,128,055 | 0.987345 |

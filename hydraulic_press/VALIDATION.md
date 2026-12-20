# Validation

Run the numerical tests from the repository root on a CUDA host.

```bash
python -m hydraulic_press.checks
python -m physstudio run hydraulic_press porcelain --gpu 0 --frames 3 --width 320 --output outputs/vase_smoke
python -m hydraulic_press.validate outputs/vase_smoke/porcelain
```

Six geometry and kernel checks passed on an RTX 3090 using Warp 1.6.2.
All three presets completed three frames through the public launcher at
320 × 320 with the original simulation resolution. The 180-frame reruns
matched all recorded shell positions, fragment poses, gap values and material
metrics.

| Recording | Minimum gap | Observations |
| --- | --- | --- |
| Can | 61 mm | Edge-length drift relative to frame zero reached 3.25% at the 99th percentile and 13.35% at the maximum. |
| Copper | 90 mm | Corresponding drift reached 1.08% and 3.41%. Front and rear displacements differed by up to 3.05 mm along one axis. |
| Porcelain | 36.5 mm | 416 of 503 links failed. Raw ram overlap reached 1.83 mm and floor overlap reached 0.58 mm. |

The edge statistics pool all links and recorded frames. The can is sensitive
to solver settings. An exploratory 16-substep run reached 28.61% maximum
edge drift. These demonstrations have no experimental force calibration
or convergence guarantee. A short check can finish before contact, so the
audit tests for irreversible change and residual height loss on full runs.

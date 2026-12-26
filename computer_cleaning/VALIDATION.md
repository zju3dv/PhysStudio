# Cleaning checks

The simulation stage writes `<output>/<scene>/validation.json`. Run with Python assertions enabled. The independent checks read the saved NumPy arrays and can be repeated from the repository root.

```bash
python computer_cleaning/keyboard/validate.py outputs/computer_cleaning/blower/blower blower
python computer_cleaning/keyboard/validate.py outputs/computer_cleaning/brush/brush brush
python computer_cleaning/vacuum/validate.py outputs/computer_cleaning/vacuum/vacuum
```

## Keyboard

The validator compares the starting particle positions with a matched control. It checks finite positions and requires fewer than a quarter of the control's final near-keytop count. The region uses |z| < 1 mm and x < 71 mm. Grains in gaps and grains outside the chassis can both lower this count.

| Warp 1.6.2 CPU run | Final near-keytop count | Moved over 1 mm relative to control |
| --- | ---: | ---: |
| Control | 13,929 | 0 |
| Blower | 1,826 | 17,820 |
| Brush | 1,148 | 14,232 |

## Vacuum

The validator reconstructs the seed, nozzle motion and first crossing times. It checks irreversible capture, positive relative speed, radius clearance, impact position, exported curves and the zero-flow control. Each region must exceed 80% collection. In the CPU run, 30,293 of 31,850 grains entered the nozzle. Peak airborne count was 2,122. Zero suction left all grains stationary.

These are full solver checks. Rendering and H.264 encoding were also tested for one 64 × 64 frame per scene with Blender 4.4.3 on CPU. The gallery uses the Blender 4.2 GPU settings. Numerical and denoising differences can change individual grains and pixels.

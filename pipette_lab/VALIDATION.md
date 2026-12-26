# Pipette validation

The harness checks all simulated states before rendering. The following reference values summarize the recorded Warp 1.6.2 CUDA trajectories. Event indices start at zero. Floating-point reductions can cause small numerical differences across devices.

| Scene | Reference observations | Independent checks |
| --- | --- | --- |
| Transfer | Six impacts at frames 135, 152, 170, 188, 206 and 224. Receiver gain 293.787 µL. | Reconstruct gas and liquid balances, shell distortion, retention and flight. Liquid drift must stay below 0.02 µL. |
| Wells | Four lanes receive 2, 3, 3 and 4 drops. The last landing is at frame 155. | Reconstruct received and airborne volume from the parcel history and compare against the four ledgers. |
| Bridge | Contacts at 28 and 108, pinch-offs at 55 and 135, coalescence at 144. Total deposit 8.84079 µL. | Recompute bridge and merged volumes, inspect the wetting sequence and check surface energy relaxation. |

## Repeat checks

Run these commands from the repository root against the default output directories. Supply the actual recording directory if you changed the output location. Leave Python assertions enabled.

```bash
python pipette_lab/transfer/test_physics.py
python pipette_lab/transfer/validate.py outputs/pipette_lab/transfer/transfer
python pipette_lab/series/validate.py wells outputs/pipette_lab/wells/wells
python pipette_lab/series/validate.py bridge outputs/pipette_lab/bridge/bridge
python pipette_lab/series/controls.py
```

For full 1080-pixel renders, each validator also accepts `--images`. The harness checks image presence, probes the encoded dimensions, codec, pixel format, frame count and rate, then decodes the movie with FFmpeg. Short renders still use a complete numerical recording. These checks assess the model and media integrity. They provide no experimental calibration of the fluid or polymer.

## Local reproduction check

With Python 3.10, Warp 1.6.2 and Blender 4.4.3 on CPU, all three scenes completed their full simulations and state checks. For each scene the harness rendered frame zero at 64 × 64 pixels, encoded an H.264 movie and verified the decoded stream. This check covers the launch sequence and first frame. It does not establish pixel agreement with the full GPU renders.

# Sponge validation

Each solver records `motion.npz`, a per-frame `ledger.csv` and `check.json`. The independent checker writes `audit.json`. Spill recovery also records the eight corner Jacobian minima in `corners.json`. The following values describe the reference CUDA recordings.

| Scene | Reference observations | Checks |
| --- | --- | --- |
| Spill recovery | 39 mL initial spill, 35.9863 mL in the beaker and 3.0137 mL retained. | Check nonnegative table clearance, positive lattice cell orientation at all eight corners, beaker rim clearance and parcel radius. |
| Soak | Minimum thickness 0.80 cm, peak pad storage 168.255 mL at frame 134. | Check immersion, rebound, minimum floor clearance, post-lift drainage and bath displacement. |
| Roller | Minimum thickness 1.08 cm, 169.292 mL net collection above the initial 8 mL film. | Check roller clearance, outflow, tray level, impact margins and final recovery. |

All scenes reconstruct the water ledger and require absolute error below 1e-9 mL. Suspended parcels count once. The audit applies to volumes in the solver. Shading, interpolated foam bulges, water mesh smoothing and surface ripples can change apparent volumes.

## Repeat checks

Run from the repository root against the default output directories. Supply the actual recording directory if you changed the output location. Leave Python assertions enabled.

```bash
python sponge_lab/sweep/check.py outputs/sponge_lab/sponge/sponge
python sponge_lab/press/check.py outputs/sponge_lab/soak/soak
python sponge_lab/press/check.py outputs/sponge_lab/roller/roller
```

The harness checks all simulated states even for short renders. It checks the requested PNG sequence before encoding, verifies codec, pixel format, dimensions, frame count and rate with ffprobe, and decodes the final MP4 with FFmpeg. The resulting stream metadata is in `inspection.json`.

## Local reproduction check

With Python 3.10, Warp 1.6.2 and Blender 4.4.3 on CPU, all three scenes completed their full simulations and state checks. For each scene the harness rendered frame zero at 64 × 64 pixels, encoded an H.264 movie and verified the decoded stream. This check covers the launch sequence and first frame. It does not establish pixel agreement with the full GPU renders.

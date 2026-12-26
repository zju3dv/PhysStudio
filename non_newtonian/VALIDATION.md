# Non-Newtonian Fluids validation

## Reference results

The recorded runs used Warp 1.6.2 on CUDA and Blender 4.2.9 LTS with Cycles OptiX. Frame numbers start at zero. These results test numerical consistency inside the models. They do not establish agreement with measured material properties. GPU reductions and render samples may vary between devices.

| Scene | Recorded observations | Numerical comparison |
| --- | --- | --- |
| [Paste](references/paste.json) | 430.03 µL dispensed, bed contact at frame 32 | Peak flow error 0.333%, final mesh volume bias −0.373% |
| [Ketchup](references/ketchup.json) | 5,430.43 µL dispensed, bed contact at frame 13 | Peak flow error 0.211%, final mesh volume bias +1.054% |
| [Oobleck](references/oobleck.json) | Slow push, impact and disabled-network control reach 24.40, 5.01 and 33.00 mm | Respective peak reactions are 0.418, 31.95 and 10.42 N |

For both dispensers, the validator compares flow against the continuous pipe integral. The maximum difference divided by peak flow must stay below 1.5%. The particle ledger must agree with discharged volume to within 0.505 particle volumes. The 2%-of-peak flow threshold identifies one interval for paste (15–117) and two for ketchup (8–58 and 76–125).

The impact trace contains three contacts at frames 15–22, 62–69 and 109–116. The validator checks rebound, force and penetration ordering, zero frictional activation in the control and volume error below 5 mm³. The recorded maximum was 0.793 mm³. The control reaches its mechanical stop.

Full state checks load every frame. They test finite arrays, mesh topology, signed volume and pigment range for the dispensers, and radial ordering and piston samples for the impact.

## Check the archived records

From the repository root, run the following with NumPy installed.

```bash
python -m non_newtonian.audit_reference
```

This command checks source and log hashes, then reruns the metric checks in a temporary folder. It does not simulate, render or check per-frame geometry. The original NPZ states are generated on a fresh run. [Production records](references/production.json) list the original script hashes, render settings and archived media measurements.

| Scene | Solver revision | Render revision | Cycles samples |
| --- | --- | --- | ---: |
| `paste` | `flow5` | `f2` | 22 |
| `ketchup` | `flow3` | `f2` | 20 |
| `oobleck` | `flow2` | `f2` | 20 |

## Check a new simulation

The harness checks all saved states before rendering. To repeat those checks against the default output folders, leave Python assertions enabled and run the commands below. Adjust the paths for a custom output folder.

```bash
python outputs/non_newtonian/paste/paste/source/verify.py outputs/non_newtonian/paste/paste --states
python outputs/non_newtonian/ketchup/ketchup/source/verify.py outputs/non_newtonian/ketchup/ketchup --states
python outputs/non_newtonian/oobleck/oobleck/source/verify.py outputs/non_newtonian/oobleck/oobleck --states
```

The harness checks that every requested PNG exists, verifies the movie's dimensions, rate, pixel format, codec and decoded frame count with ffprobe, then decodes the complete stream with FFmpeg.

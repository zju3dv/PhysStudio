# Inflation and Deflation validation

## Reference results

The recorded runs used Warp 1.6.2 on CUDA and Blender 4.2.9 LTS with Cycles OptiX. Frame numbers start at zero. These results test numerical consistency inside the models. They do not establish agreement with measured material properties. GPU reductions and render samples may vary between devices.

| Scene | Reference observation | Consistency check |
| --- | --- | --- |
| [Pack](references/pack.json) | The large opening seals at frame 101. The final volume is 20.49% of the initial volume. | The trapped gas inventory remains constant after sealing. |
| [Balloon](references/balloon.json) | Contact at 91 and rupture at 99. Edge stretch reaches 2.899 with indentation 0.0741 L. | The first sample satisfying the failure criteria matches the rupture frame. A total of 460 links release. |
| [No-needle control](references/balloon_no_pin.json) | The volume reaches 7.411 times its starting value at frame 59 and the shell stays closed. | No contact, rupture or cut links. |
| [Cushion](references/cushion.json) | The guided sphere reaches its lowest point at 31. The final volume is 99.36% of the initial volume. | Inventory stays constant and the peak gauge pressure reaches 81.82 model units. |

The two volume estimates must agree to within 10⁻⁴ L³ while the shell is closed. After puncture the validator expects undefined volume and zero retained inventory. The cushion's minimum recorded contact gap is −0.00317 L against the enlarged collision radius, within the −0.0049 L tolerance.

A full simulation audit also checks vertex positions, fixed vertices, topology dimensions, timing and closed volume. The needle audit checks proximity of the opening to the tip. The recorded geometry audit for the default and control balloon runs is preserved in [production.json](references/production.json).

## Check the archived records

From the repository root, run the following with NumPy installed.

```bash
python -m pneumatic_membranes.audit_reference
```

This command checks source and log hashes, then reruns the metric checks in a temporary folder. It does not simulate, render or check per-frame geometry. The original NPZ states are generated on a fresh run. [Production records](references/production.json) list the original script hashes, render settings and archived media measurements.

| Scene | Solver revision | Render revision | Cycles samples |
| --- | --- | --- | ---: |
| `pack` | `s2b` | `f2` | 18 |
| `balloon` | `needle1` | `f3` | 18 |
| `cushion` | `s2` | `f2` | 16 |

## Check a new simulation

The harness checks all saved states before rendering. To repeat those checks against the default output folders, leave Python assertions enabled and run the commands below. Adjust the paths for a custom output folder.

```bash
python outputs/pneumatic_membranes/pack/pack/source/audit.py outputs/pneumatic_membranes/pack/pack
python outputs/pneumatic_membranes/balloon/balloon/source/audit.py outputs/pneumatic_membranes/balloon/balloon
python outputs/pneumatic_membranes/cushion/cushion/source/audit.py outputs/pneumatic_membranes/cushion/cushion
```

The harness checks that every requested PNG exists, verifies the movie's dimensions, rate, pixel format, codec and decoded frame count with ffprobe, then decodes the complete stream with FFmpeg.

# Paper checks

The simulation stage checks the full cache before rendering and writes `<output>/<scene>/validation.json`. Run the checks with Python assertions enabled. To repeat a check from the repository root, use the saved scene directory.

```bash
python -m paper_lab.validate tear outputs/paper_lab/tear/tear
```

For the dart, check the topology size, finite positions, sheet area, table clearance and closure of the four first creases. The solver also repeats the angular update with twice as many substeps and records a weaker press in `physics.json`. For each tear, check that a connected front opens in order and stays open. For the tissue, the lowest sheet vertex must clear the top of the lid before the first release.

| Scene | Warp 1.6.2 CPU reference |
| --- | --- |
| Airplane | Maximum absolute area error 0.0143 mm² on 62,370 mm² |
| A4 tear | First release at frame 10 and all 45 bonds open at frame 81 |
| Tissue | Above the lid at frame 59, first release at 106 and all 49 bonds open at 224 |

Indices start at zero and time advances at 24 fps. Each solver ran for the full duration. Each rendering path also produced a single 64 × 64 H.264 test frame. These checks cover saved states and basic rendering. They do not prove continuous collision freedom, material calibration or identical pixels across devices.

To verify the shared images from the repository root on macOS, run `(cd paper_lab && shasum -a 256 -c surface/checksums.txt)`.

"""Forward smoke transport and optical-depth Gaussian rendering."""
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
PRESETS = json.loads((HERE / "presets.json").read_text())
FPS = 30
CRF = 14


def validate(scene, frames, width, gpu):
    if not gpu.isdecimal():
        raise ValueError("Smoke Splats requires a numeric GPU index")
    if width is not None and (width < 32 or width % 16):
        raise ValueError("Choose a multiple of 16 at least 32 pixels wide for an 8:9 movie")
    preset = PRESETS[scene]
    count = preset["study"]["frames"] - preset["first"]
    if frames is not None and not 2 <= frames <= count:
        raise ValueError(f"Choose 2 to {count} frames for {scene}")


def register_take(folder, settings):
    """Publish one complete description, including when two render workers start together."""
    path = folder / "take.json"
    if not path.exists():
        with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as tmp:
            json.dump(settings, tmp, indent=2)
            tmp.write("\n")
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            pass
        finally:
            Path(tmp.name).unlink()
    if json.loads(path.read_text()) != settings:
        raise ValueError("Choose a new --take for different render settings")

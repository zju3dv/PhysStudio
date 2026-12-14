"""Prepare the procedural obstacle locally with headless Blender."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from physstudio.paths import data_path
from . import HERE


def suzanne():
    folder = data_path("smoke_splats", "suzanne")
    path = folder / "suzanne.npz"
    script = HERE / "export_suzanne.py"
    source = sha256(script.read_bytes()).hexdigest()
    if not folder.exists():
        blender = shutil.which(os.environ.get("BLENDER", "blender"))
        if not blender:
            raise FileNotFoundError("Set BLENDER to the Blender 4.2 executable for Suzanne")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            work = Path(tmp) / "mesh"
            subprocess.run(
                [blender, "-b", "-t", "6", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(script), "--", str(work)],
                check=True, env=dict(os.environ, XDG_CACHE_HOME=tmp, TMPDIR=tmp),
            )
            info = work / "asset.json"
            record = json.loads(info.read_text())
            record["export_sha256"] = source
            record["mesh_sha256"] = sha256((work / path.name).read_bytes()).hexdigest()
            info.write_text(json.dumps(record, indent=2) + "\n")
            try:
                work.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    meta = json.loads((folder / "asset.json").read_text())
    if (meta.get("export_sha256") != source or not path.is_file()
            or meta.get("mesh_sha256") != sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"Unexpected mesh or exporter. Move {folder} aside to regenerate it.")
    return path


if __name__ == "__main__":
    print(suzanne())

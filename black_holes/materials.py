"""Atomically build the procedural background once per generator revision."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from physstudio.paths import data_path
from . import sky


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def backgrounds():
    key = digest(Path(sky.__file__))
    folder = data_path("black_holes", key[:16])
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp) / "sky"
            sky.main(stage)
            meta = {"generator": key, "files": {p.name: digest(p) for p in stage.glob("*.npy")}}
            (stage / "hashes.json").write_text(json.dumps(meta, indent=2))
            try:
                stage.rename(folder)
            except OSError:
                if not folder.exists():
                    raise
    meta = json.loads((folder / "hashes.json").read_text())
    files = {name: digest(folder / name) for name in ("galaxy.npy", "stars.npy")}
    if meta != {"generator": key, "files": files}:
        raise ValueError(
            f"Invalid background cache at {folder}. Choose a fresh PHYSSTUDIO_DATA_ROOT."
        )
    return folder

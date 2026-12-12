"""Verify the authors' data archive and install just the two TetWild meshes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from physstudio.paths import data_path

ASSETS = json.loads(Path(__file__).with_name("references").joinpath("assets.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def verify(path, record):
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(
            f"Unexpected size or SHA-256 for {path}. Check the archive version in references/assets.json."
        )
    return path


def mesh_path(case):
    mesh = ASSETS["meshes"][case]
    dest = data_path("anisompm")
    path = dest / Path(mesh["member"]).name
    if path.is_symlink() or not path.resolve().is_relative_to(dest.resolve()):
        raise ValueError(f"Unsafe mesh destination {path}")
    return path


def require(case):
    path = mesh_path(case)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m physstudio fetch anisompm")
    return verify(path, ASSETS["meshes"][case])


def fetch(archive=None):
    directory = data_path("anisompm")
    directory.mkdir(exist_ok=True, parents=True)
    needed = []
    for case in ASSETS["meshes"]:
        if mesh_path(case).exists():
            require(case)
        else:
            needed.append(case)
    if not needed:
        print("Verified cached meshes in", directory)
        return
    with tempfile.TemporaryDirectory(prefix="fetch-", dir=directory) as temp:
        if archive is None:
            archive = Path(temp) / "Data.zip"
            print("Downloading the AnisoMPM archive", ASSETS["archive"], flush=True)
            try:
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--connect-timeout",
                        "20",
                        "--retry",
                        "3",
                        "--max-filesize",
                        str(ASSETS["bytes"]),
                        "--output",
                        str(archive),
                        ASSETS["url"],
                    ],
                    check=True,
                )
                verify(archive, ASSETS)
            except (OSError, subprocess.CalledProcessError, ValueError) as e:
                raise RuntimeError(
                    f"Download the original ZIP from {ASSETS['archive']} and run python -m anisompm.fetch --archive /path/to/Data.zip"
                ) from e
        else:
            verify(archive, ASSETS)
        with zipfile.ZipFile(archive) as z:
            for case in needed:
                entry = ASSETS["meshes"][case]
                file = z.getinfo(entry["member"])
                if file.file_size != entry["bytes"]:
                    raise ValueError(file.filename)
                target = mesh_path(case)
                part = Path(temp) / target.name
                with z.open(file) as src, part.open("xb") as dst:
                    while block := src.read(8 << 20):
                        dst.write(block)
                verify(part, entry)
        # Publish only verified bytes. A concurrent installation can also win.
        for case in needed:
            target = mesh_path(case)
            try:
                target.hardlink_to(Path(temp) / target.name)
            except FileExistsError:
                require(case)
            print("Verified", target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Use a local copy of the original Data.zip")
    fetch(p.parse_args().archive)

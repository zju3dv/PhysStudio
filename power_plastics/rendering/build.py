"""Build and cache the OptiX 7.7 tracer with the installed CUDA toolkit."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def toolchain():
    optix = os.environ.get("OPTIX_ROOT")
    if not optix or not (Path(optix).expanduser() / "include/optix.h").is_file():
        raise FileNotFoundError(
            "Set OPTIX_ROOT to the OptiX 7.7 header checkout as described in power_plastics/README.md"
        )
    cuda = os.environ.get("CUDA_HOME")
    nvcc = str(Path(cuda).expanduser() / "bin/nvcc") if cuda else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file():
        raise FileNotFoundError("Set CUDA_HOME to a toolkit containing bin/nvcc")
    return Path(nvcc).resolve().parent.parent, Path(optix).expanduser().resolve()


def build(cache):
    cuda, optix = toolchain()
    nvcc = cuda / "bin/nvcc"
    cxx = os.environ.get("CXX", "g++")
    arch = os.environ.get("POWER_PLASTICS_ARCH", "compute_86")
    # Include all headers, tool versions and the build flags in the cache key.
    key = hashlib.sha256()
    files = [HERE / name for name in ("motion.cpp", "path.cu", "image.h", "build.py")]
    for path in files + sorted((optix / "include").rglob("*.h")):
        key.update(path.read_bytes())
    for compiler in (nvcc, cxx):
        key.update(subprocess.check_output([compiler, "--version"]))
    key.update(json.dumps([arch, cxx, str(cuda), str(optix)]).encode())
    directory = cache / key.hexdigest()[:20]
    directory.mkdir(parents=True, exist_ok=True)
    lib, ptx = directory / "motion.so", directory / "path.ptx"
    if lib.exists() and ptx.exists():
        return lib, ptx

    include = "-I" + str(optix / "include")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        path = Path(temp)
        subprocess.run(
            [
                cxx,
                "-shared",
                "-std=c++17",
                "-O3",
                "-fPIC",
                include,
                "-I" + str(cuda / "include"),
                HERE / "motion.cpp",
                "-L" + str(cuda / "lib64"),
                "-lcudart",
                "-ldl",
                "-o",
                path / lib.name,
            ],
            check=True,
        )
        subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "-arch=" + arch,
                "--ptx",
                "-O3",
                "--use_fast_math",
                include,
                HERE / "path.cu",
                "-o",
                path / ptx.name,
            ],
            check=True,
        )
        (path / lib.name).replace(lib)
        (path / ptx.name).replace(ptx)
    return lib, ptx

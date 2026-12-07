"""Build a cached, dependency-free sandbox shared library on macOS or Linux."""

import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tempfile


def build_native_library(build_dir: str | Path | None = None) -> Path:
    source = Path(__file__).with_name("sandbox_core.cpp")
    command = shlex.split(os.environ.get("CXX", ""))
    if not command:
        compiler = shutil.which("clang++") or shutil.which("g++")
        if compiler:
            command = [compiler]
    if not command or not shutil.which(command[0]):
        raise RuntimeError("Install clang++ or g++, or set CXX to a C++17 compiler")
    flags = ["-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off"]
    identity = [*command, *flags, platform.system(), platform.machine()]
    digest = hashlib.sha256(source.read_bytes() + source.with_suffix(".h").read_bytes()
                            + repr(identity).encode()).hexdigest()[:20]
    if build_dir is None:
        checkout = source.parents[3]
        cache = Path(os.environ["XDG_CACHE_HOME"]) if os.environ.get("XDG_CACHE_HOME") else None
        if cache is not None:
            build_dir = cache / "opensts" / "native"
        elif (checkout / "pyproject.toml").is_file():
            build_dir = checkout / "build" / "native"
        else:
            build_dir = Path.home() / ".cache" / "opensts" / "native"
    directory = Path(build_dir).expanduser().resolve()
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    target = directory / f"sandbox-{digest}{suffix}"
    if not target.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        # Separate temporary outputs keep concurrent builds and failed links from exposing a partial library.
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            output = Path(temporary) / target.name
            result = subprocess.run([*command, *flags, str(source), "-o", str(output)],
                                    capture_output=True, text=True, check=False)
            if result.returncode:
                raise RuntimeError(f"Native sandbox compilation failed:\n{result.stderr.strip()}")
            output.replace(target)
    return target

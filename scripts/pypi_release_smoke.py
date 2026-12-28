"""Install a release from PyPI into a fresh environment and run `wheel_smoke.py` on it.

PyPI may take some minutes to serve a release, so a failed install is tried again; the smoke is not.
"""

import argparse
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

PATIENCE = 300  # seconds
PAUSE = 10


def retry(
    install: Callable[[], object],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], object] = time.sleep,
) -> None:
    """Calls `install` until it succeeds; after PATIENCE its last failure is raised."""
    deadline = clock() + PATIENCE
    while True:
        try:
            install()
            return
        except subprocess.CalledProcessError:
            if clock() + PAUSE > deadline:
                raise
        sleep(PAUSE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="the published version, such as 0.2.0a1")
    version = parser.parse_args().version
    with tempfile.TemporaryDirectory(prefix="increment-pypi-smoke-") as folder:
        environment = Path(folder, "venv")
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        subprocess.run(["uv", "venv", "--python", "3.12", environment], check=True)
        command = ["uv", "pip", "install", "--python", python, "--refresh-package", "increment"]
        command += ["--default-index", "https://pypi.org/simple", f"increment=={version}", "polars"]
        try:
            retry(lambda: subprocess.run(command, check=True))
        except subprocess.CalledProcessError:
            sys.exit(f"{version} is published, but could not be installed in {PATIENCE} seconds")
        smoke = Path(__file__).resolve().with_name("wheel_smoke.py")
        subprocess.run([python, smoke, "--expected-version", version], cwd=folder, check=True)


if __name__ == "__main__":
    main()

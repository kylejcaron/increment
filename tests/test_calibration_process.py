"""Calibration subprocess timeout behavior."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from calibration._process import run_with_timeout


@pytest.mark.integration
@pytest.mark.slow
def test_outer_timeout_stops_nested_worker_process(tmp_path: Path) -> None:
    worker_pid_file = tmp_path / "worker.pid"
    controller = tmp_path / "controller.py"
    worker_code = (
        "import os,pathlib,signal,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));"
        "time.sleep(60)"
    )
    controller.write_text(
        "import sys\n"
        "from calibration._process import run_with_timeout\n"
        "run_with_timeout([sys.executable, '-c', "
        f"{worker_code!r}, sys.argv[1]], 60)\n"
    )

    assert run_with_timeout([sys.executable, str(controller), str(worker_pid_file)], 2) == 124
    worker_pid = int(worker_pid_file.read_text())
    try:
        with pytest.raises(OSError):
            os.kill(worker_pid, 0)
    finally:
        try:
            os.kill(worker_pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except OSError:
            pass


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(os.name != "posix", reason="requires a signal wakeup pipe")
def test_cancellation_stops_worker_started_during_launch(tmp_path: Path) -> None:
    worker_pid_file = tmp_path / "worker.pid"
    worker_code = (
        "import os,pathlib,signal,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));"
        "print('worker ready', file=sys.stderr, flush=True);"
        "print('worker ready', flush=True);"
        "time.sleep(60)"
    )
    controller = tmp_path / "controller.py"
    controller.write_text(
        "import os, signal, subprocess, sys\n"
        "from calibration._process import run_with_timeout\n"
        "read_fd, write_fd = os.pipe()\n"
        "os.set_blocking(write_fd, False)\n"
        "signal.set_wakeup_fd(write_fd)\n"
        "class PausedLaunch(subprocess.Popen):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        "        # Deliver TERM after spawning, but before handing over the child.\n"
        "        assert os.read(read_fd, 1) == bytes([signal.SIGTERM])\n"
        "subprocess.Popen = PausedLaunch\n"
        f"raise SystemExit(run_with_timeout([sys.executable, '-c', {worker_code!r}, sys.argv[1]], 60))\n"
    )
    with subprocess.Popen(
        [sys.executable, str(controller), str(worker_pid_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        worker_exited = False
        try:
            assert process.stdout is not None
            assert select.select([process.stdout], [], [], 40)[0]
            assert process.stdout.readline() == "worker ready\n"
            worker_pid = int(worker_pid_file.read_text())
            process.terminate()
            assert process.wait(timeout=5) == 128 + signal.SIGTERM
            with pytest.raises(ProcessLookupError):
                os.kill(worker_pid, 0)
            worker_exited = True
            _, stderr = process.communicate(timeout=40)
            assert "worker ready" in stderr
        finally:
            if not worker_exited and worker_pid_file.exists():
                with suppress(ProcessLookupError):
                    os.kill(int(worker_pid_file.read_text()), signal.SIGKILL)
            if process.poll() is None:
                process.kill()


@pytest.mark.integration
def test_calibration_subprocess_returns_child_status() -> None:
    assert run_with_timeout([sys.executable, "-c", "raise SystemExit(7)"], 10) == 7


@pytest.mark.integration
def test_calibration_subprocess_timeout_returns_124() -> None:
    assert run_with_timeout([sys.executable, "-c", "import time; time.sleep(10)"], 0.1) == 124

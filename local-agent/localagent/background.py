"""Long-running background shell processes.

Lets the agent start a process (e.g. a dev server, a build watcher), keep
working, and poll its output later — like Claude Code's run_in_background /
BashOutput.
"""

from __future__ import annotations

import itertools
import subprocess
import threading
from pathlib import Path


class BackgroundJob:
    def __init__(self, job_id: str, command: str, proc: subprocess.Popen):
        self.id = job_id
        self.command = command
        self.proc = proc
        self._lines: list[str] = []
        self._read = 0
        self._lock = threading.Lock()
        self.exit_code: int | None = None
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        if self.proc.stdout:
            for line in self.proc.stdout:
                with self._lock:
                    self._lines.append(line)
        self.exit_code = self.proc.wait()

    def new_output(self) -> str:
        with self._lock:
            chunk = "".join(self._lines[self._read:])
            self._read = len(self._lines)
        return chunk

    def status(self) -> str:
        return "running" if self.exit_code is None else f"exited({self.exit_code})"

    def kill(self) -> None:
        try:
            self.proc.terminate()
        except Exception:
            pass


class BackgroundManager:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.jobs: dict[str, BackgroundJob] = {}
        self._ids = itertools.count(1)

    def start(self, command: str, cwd: Path | None = None) -> BackgroundJob:
        proc = subprocess.Popen(
            command, shell=True, cwd=str(cwd or self.workspace),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        job = BackgroundJob(f"bg{next(self._ids)}", command, proc)
        self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> BackgroundJob | None:
        return self.jobs.get(job_id)

    def list(self) -> list[BackgroundJob]:
        return list(self.jobs.values())

    def stop_all(self) -> None:
        for job in self.jobs.values():
            job.kill()

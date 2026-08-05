"""Long-running background shell processes.

Lets the agent start a process (e.g. a dev server, a build watcher), keep
working, and poll its output incrementally while it runs.

Two things this module has to get right, because the agent cannot see the
consequences of getting them wrong: a killed job must take its CHILDREN with it
(``npm run dev`` is a shell that spawns node; killing the shell alone leaves the
port bound and the process running after Loca exits), and output must be bounded
(a chatty dev server left running for an hour would otherwise grow without limit).
"""

from __future__ import annotations

import collections
import itertools
import os
import signal
import subprocess
import threading
from pathlib import Path

# Lines retained per job, and the per-line clip. A watcher can emit megabytes;
# the model only ever reads the recent tail.
MAX_LINES = 2000
MAX_LINE_CHARS = 4000


def kill_tree(proc: subprocess.Popen, grace: float = 2.0) -> None:
    """Terminate a process AND its children.

    ``shell=True`` means proc is /bin/sh; whatever it started is a child in the same
    process group, so signalling the group is the only way to stop the real work.
    """
    if proc.poll() is not None:
        return
    try:
        group = os.getpgid(proc.pid)
    except (ProcessLookupError, PermissionError, AttributeError, OSError):
        group = None
    try:
        if group is not None:
            os.killpg(group, signal.SIGTERM)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
        if group is not None:
            os.killpg(group, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait(timeout=grace)
    except (ProcessLookupError, PermissionError, OSError, subprocess.TimeoutExpired):
        pass  # already gone, or not ours to signal


def popen_kwargs() -> dict:
    """Popen options that put the child in its own process group (POSIX)."""
    return {"start_new_session": True} if os.name == "posix" else {}


class BackgroundJob:
    def __init__(self, job_id: str, command: str, proc: subprocess.Popen):
        self.id = job_id
        self.command = command
        self.proc = proc
        self._lines: collections.deque[str] = collections.deque(maxlen=MAX_LINES)
        self._total = 0  # lines ever produced (may exceed what we kept)
        self._read = 0
        self._lock = threading.Lock()
        self.exit_code: int | None = None
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        if self.proc.stdout:
            for line in self.proc.stdout:
                with self._lock:
                    self._lines.append(line[:MAX_LINE_CHARS])
                    self._total += 1
        self.exit_code = self.proc.wait()

    def new_output(self) -> str:
        """Output since the last call, with a note if the buffer overflowed."""
        with self._lock:
            unread = self._total - self._read
            available = min(unread, len(self._lines))
            dropped = unread - available
            chunk = "".join(list(self._lines)[len(self._lines) - available:]) if available else ""
            self._read = self._total
        if dropped:
            chunk = (
                f"[{dropped} earlier line(s) dropped — this job's buffer keeps the last "
                f"{MAX_LINES} lines]\n" + chunk
            )
        return chunk

    def status(self) -> str:
        return "running" if self.exit_code is None else f"exited({self.exit_code})"

    def kill(self) -> None:
        kill_tree(self.proc)


class BackgroundManager:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.jobs: dict[str, BackgroundJob] = {}
        self._ids = itertools.count(1)

    def start(self, command: str, cwd: Path | None = None) -> BackgroundJob:
        proc = subprocess.Popen(
            command, shell=True, cwd=str(cwd or self.workspace),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            **popen_kwargs(),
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

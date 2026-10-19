"""Background jobs for the Studio: one GPU worker, progress polling, results on disk."""
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    result: dict = field(default_factory=dict)
    error: str = ""
    dir: Path | None = None
    cancelled: bool = False  # set by the Stop button; long jobs check it between pieces
    started: float | None = None
    finished: float | None = None

    def public(self) -> dict:
        elapsed = ((self.finished or time.time()) - self.started) if self.started else 0.0
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": round(self.progress, 3),
                "message": self.message, "result": self.result, "error": self.error,
                "cancelled": self.cancelled, "elapsed": round(elapsed, 1)}


class JobRunner:
    """Runs jobs one at a time (the GPU is shared); `inline=True` runs them synchronously (tests)."""

    def __init__(self, root: Path, inline: bool = False):
        self.root = root
        self.inline = inline
        self.jobs: dict[str, Job] = {}
        self._pool = None if inline else ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[Job], dict[str, Any]]) -> Job:
        job = Job(uuid.uuid4().hex[:12], kind)
        job.dir = self.root / job.id
        job.dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.jobs[job.id] = job

        def run():
            if job.cancelled:  # stopped while waiting for the GPU
                job.status = "cancelled"
                return
            job.status, job.started = "running", time.time()
            try:
                job.result = fn(job) or {}
                job.status, job.progress = "done", 1.0
            except Exception as e:  # surfaced to the UI, never swallowed
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            finally:
                job.finished = time.time()

        if self.inline:
            run()
        else:
            self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        """A job by id. A written piece from before the Studio last restarted is found again from
        its files, so an open page carries on with it (rendering, takes, export)."""
        job = self.jobs.get(job_id)
        if job is None and re.fullmatch(r"[0-9a-f]{12}", job_id) and (self.root / job_id / "takes.npz").exists():
            job = Job(job_id, "write", status="done", progress=1.0, dir=self.root / job_id)
            with self._lock:
                job = self.jobs.setdefault(job_id, job)
        return job

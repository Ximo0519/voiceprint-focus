"""单 worker 串行队列。

- 同一时刻只跑一个 job（与"独占机器 + 演示级"定位一致）；
- handler 通过 ctx.progress()/ctx.artifact() 汇报，ctx.should_cancel() 轮询取消；
- 取消只置标记，由 handler 在安全点退出并抛 JobCanceled。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

from jobs import Job, JobStore


class JobCanceled(Exception):
    pass


class JobContext:
    def __init__(self, store: JobStore, job: Job):
        self.store = store
        self.job = job

    def progress(self, value: float) -> None:
        v = max(0.0, min(1.0, float(value)))
        self.store.update(self.job.id, progress=v)

    def artifact(self, key: str, value: Any) -> None:
        cur = self.store.get(self.job.id)
        arts = dict(cur.artifacts) if cur else {}
        arts[key] = value
        self.store.update(self.job.id, artifacts=arts)

    def should_cancel(self) -> bool:
        return self.store.should_cancel(self.job.id)

    def check_cancel(self) -> None:
        if self.should_cancel():
            raise JobCanceled()


Handler = Callable[[Job, JobContext], dict[str, Any] | None]


class JobQueue:
    def __init__(self, store: JobStore, handlers: dict[str, Handler], poll_s: float = 0.1):
        self.store = store
        self.handlers = handlers
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def submit(self, jtype: str, meta: dict[str, Any] | None = None) -> Job:
        if jtype not in self.handlers:
            raise ValueError(f"没有处理该类型 job 的 handler: {jtype}")
        return self.store.create(jtype, meta)

    def cancel(self, job_id: str) -> Job:
        job = self.store.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status == "queued":
            return self.store.mark_canceled(job_id)
        return self.store.request_cancel(job_id)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="job-queue", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self.store.next_queued()
            if job is None:
                time.sleep(self.poll_s)
                continue
            if job.cancel_requested:
                self.store.mark_canceled(job.id)
                continue
            self._execute(job)

    def _execute(self, job: Job) -> None:
        self.store.mark_running(job.id)
        ctx = JobContext(self.store, job)
        try:
            artifacts = self.handlers[job.type](job, ctx) or {}
            if ctx.should_cancel():
                raise JobCanceled()
            self.store.mark_done(job.id, artifacts)
        except JobCanceled:
            self.store.mark_canceled(job.id)
        except Exception as e:  # noqa: BLE001
            self.store.mark_failed(job.id, f"{type(e).__name__}: {e}")

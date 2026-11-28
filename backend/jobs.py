"""统一 job 模型：状态、进度、产物、取消标记。

落盘为 jobs/<id>.json，采用临时文件 + os.replace 保证原子性。
不依赖 FastAPI，便于单测。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

STATUSES = ("queued", "running", "done", "failed", "canceled")
TERMINAL = ("done", "failed", "canceled")


@dataclass
class Job:
    id: str
    type: str
    status: str = "queued"
    progress: float = 0.0
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0
    cancel_requested: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, job_id: str) -> str:
        # 只允许安全字符，避免路径穿越
        if not job_id or any(c not in "0123456789abcdef" for c in job_id):
            raise ValueError("非法 job id")
        return os.path.join(self.root, f"{job_id}.json")

    def _write(self, job: Job) -> None:
        job.updated_at = time.time()
        path = self._path(job.id)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(job.to_dict(), f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def create(self, jtype: str, meta: dict[str, Any] | None = None) -> Job:
        with self._lock:
            now = time.time()
            job = Job(
                id=uuid.uuid4().hex[:16],
                type=jtype,
                meta=dict(meta or {}),
                created_at=now,
                updated_at=now,
            )
            self._write(job)
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            try:
                with open(self._path(job_id), "r", encoding="utf-8") as f:
                    data = json.load(f)
            except FileNotFoundError:
                return None
        return Job(**data)

    def list(self, limit: int = 50) -> list[Job]:
        with self._lock:
            if not os.path.isdir(self.root):
                return []
            files = [f for f in os.listdir(self.root) if f.endswith(".json")]
            jobs: list[Job] = []
            for name in files:
                try:
                    with open(os.path.join(self.root, name), "r", encoding="utf-8") as f:
                        jobs.append(Job(**json.load(f)))
                except (json.JSONDecodeError, TypeError, OSError):
                    continue
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]

    def update(self, job_id: str, **fields: Any) -> Job:
        with self._lock:
            job = self.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if "status" in fields and fields["status"] not in STATUSES:
                raise ValueError(f"非法状态: {fields['status']}")
            for k, v in fields.items():
                if not hasattr(job, k):
                    raise ValueError(f"未知字段: {k}")
                setattr(job, k, v)
            self._write(job)
            return job

    def request_cancel(self, job_id: str) -> Job:
        return self.update(job_id, cancel_requested=True)

    def should_cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        return bool(job and job.cancel_requested)

    def next_queued(self) -> Job | None:
        jobs = [j for j in self.list(limit=200) if j.status == "queued"]
        if not jobs:
            return None
        return min(jobs, key=lambda j: j.created_at)

    def mark_running(self, job_id: str) -> Job:
        return self.update(job_id, status="running", progress=0.0, error="")

    def mark_done(self, job_id: str, artifacts: dict[str, Any] | None = None) -> Job:
        return self.update(job_id, status="done", progress=1.0, artifacts=dict(artifacts or {}))

    def mark_failed(self, job_id: str, message: str) -> Job:
        return self.update(job_id, status="failed", error=str(message)[:2000])

    def mark_canceled(self, job_id: str) -> Job:
        return self.update(job_id, status="canceled", error="")

import time

from jobqueue import JobCanceled, JobQueue
from jobs import JobStore


def test_create_get_and_persist(tmp_path):
    root = str(tmp_path / "jobs")
    store = JobStore(root)
    job = store.create("probe", {"filename": "a.mp4"})
    assert job.status == "queued" and job.progress == 0.0

    again = JobStore(root).get(job.id)  # 新实例仍能读到（重启恢复）
    assert again is not None and again.meta["filename"] == "a.mp4"


def test_list_sorted_and_cancel(tmp_path):
    store = JobStore(str(tmp_path))
    a = store.create("probe")
    time.sleep(0.01)
    b = store.create("probe")
    assert [j.id for j in store.list()][0] == b.id

    store.request_cancel(a.id)
    assert store.should_cancel(a.id) is True
    assert store.should_cancel(b.id) is False


def test_illegal_id_rejected(tmp_path):
    store = JobStore(str(tmp_path))
    for bad in ("", "../x", "ABC"):
        try:
            store.get(bad)
        except ValueError:
            continue
        raise AssertionError(f"应拒绝非法 id: {bad}")


def test_queue_runs_single_worker_in_order(tmp_path):
    store = JobStore(str(tmp_path))
    seen: list[str] = []

    def handler(job, ctx):
        ctx.progress(0.5)
        seen.append(job.id)
        return {"ok": True}

    q = JobQueue(store, {"demo": handler}, poll_s=0.01)
    j1 = q.submit("demo")
    j2 = q.submit("demo")
    q.start()
    try:
        deadline = time.time() + 5
        while time.time() < deadline:
            if all(store.get(j.id).status == "done" for j in (j1, j2)):
                break
            time.sleep(0.02)
    finally:
        q.stop()

    assert seen == [j1.id, j2.id]  # 串行且按提交顺序
    assert store.get(j1.id).artifacts == {"ok": True}
    assert store.get(j1.id).progress == 1.0


def test_queue_cancel_running_job(tmp_path):
    store = JobStore(str(tmp_path))

    def handler(job, ctx):
        for _ in range(200):
            if ctx.should_cancel():
                raise JobCanceled()
            time.sleep(0.01)
        return {}

    q = JobQueue(store, {"slow": handler}, poll_s=0.01)
    job = q.submit("slow")
    q.start()
    try:
        deadline = time.time() + 3
        while time.time() < deadline and store.get(job.id).status != "running":
            time.sleep(0.01)
        q.cancel(job.id)
        deadline = time.time() + 5
        while time.time() < deadline:
            if store.get(job.id).status == "canceled":
                break
            time.sleep(0.02)
    finally:
        q.stop()
    assert store.get(job.id).status == "canceled"


def test_queue_cancel_queued_job(tmp_path):
    store = JobStore(str(tmp_path))
    q = JobQueue(store, {"noop": lambda job, ctx: {}}, poll_s=0.01)
    job = q.submit("noop")
    assert q.cancel(job.id).status == "canceled"

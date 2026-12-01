"""Chạy job nặng (sinh dữ liệu, huấn luyện) ở luồng nền, mỗi lúc một job; đẩy tiến độ qua sự kiện."""
from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from typing import Any, Callable

log = logging.getLogger("voicecmd.jobs")


class JobCancelled(Exception):
    pass


class JobContext:
    """Thứ job nhận được để báo tiến độ và kiểm tra huỷ."""

    def __init__(self, job: dict, lock: threading.Lock):
        self._job, self._lock = job, lock

    def emit(self, type_: str, **data: Any) -> None:
        with self._lock:
            ev = {"seq": len(self._job["events"]), "t": round(time.time() - self._job["started"], 2), "type": type_, **data}
            self._job["events"].append(ev)
            if "progress" in data:
                self._job["progress"] = float(data["progress"])
            if "message" in data:
                self._job["message"] = data["message"]

    def check(self) -> None:
        if self._job["cancel"]:
            raise JobCancelled()


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._job: dict | None = None
        self._history: list[dict] = []

    def busy(self) -> bool:
        return self._job is not None and self._job["state"] == "running"

    def start(self, kind: str, fn: Callable[[JobContext], Any]) -> dict:
        with self._lock:
            if self.busy():
                raise RuntimeError(f"Đang chạy một việc khác ({self._job['kind']})")
            job = {"id": uuid.uuid4().hex[:8], "kind": kind, "state": "running", "progress": 0.0, "message": "Bắt đầu…",
                   "started": time.time(), "finished": None, "result": None, "error": None, "events": [], "cancel": False}
            self._job = job
        ctx = JobContext(job, self._lock)

        def run():
            try:
                result = fn(ctx)
                state, extra = "done", {"result": result}
            except JobCancelled:
                state, extra = "cancelled", {}
            except Exception as e:  # lỗi trong job: ghi lại để giao diện hiển thị
                log.exception("job %s lỗi", kind)
                state, extra = "error", {"error": str(e), "trace": traceback.format_exc(limit=5)}
            with self._lock:
                job.update(state=state, finished=time.time(), **{k: v for k, v in extra.items() if k in ("result", "error")})
                job["events"].append({"seq": len(job["events"]), "t": round(time.time() - job["started"], 2), "type": "end", "state": state,
                                      **({"error": extra["error"]} if "error" in extra else {}),
                                      **({"result": extra["result"]} if "result" in extra else {})})
                self._history.append({k: job[k] for k in ("id", "kind", "state", "started", "finished", "error")})

        threading.Thread(target=run, daemon=True, name=f"job-{kind}").start()
        return self.status()

    def cancel(self) -> bool:
        with self._lock:
            if self.busy():
                self._job["cancel"] = True
                return True
            return False

    def status(self, since: int | None = None) -> dict | None:
        with self._lock:
            if not self._job:
                return None
            j = self._job
            out = {k: j[k] for k in ("id", "kind", "state", "progress", "message", "started", "finished", "result", "error")}
            out["events"] = j["events"][since:] if since is not None else []
            out["n_events"] = len(j["events"])
            return out

    def wait(self, timeout: float = 600) -> dict | None:
        """Chờ job hiện tại xong (dùng trong test / script)."""
        t0 = time.time()
        while self.busy() and time.time() - t0 < timeout:
            time.sleep(0.1)
        return self.status()

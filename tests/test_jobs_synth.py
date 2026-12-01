import time

import numpy as np
import pytest

from app.core import synth
from app.core.jobs import JobManager


def test_job_manager_progress_cancel_and_errors():
    jm = JobManager()

    def slow(ctx):
        for i in range(50):
            ctx.check(); ctx.emit("progress", progress=i / 50, message=f"{i}"); time.sleep(0.01)
        return {"ok": True}
    jm.start("demo", slow)
    with pytest.raises(RuntimeError):
        jm.start("other", slow)                       # chỉ một job một lúc
    st = jm.wait()
    assert st["state"] == "done" and st["result"] == {"ok": True}
    assert jm.status(0)["events"][-1]["type"] == "end"

    jm.start("demo", slow); time.sleep(0.05); jm.cancel()
    assert jm.wait()["state"] == "cancelled"

    jm.start("bad", lambda ctx: 1 / 0)
    st = jm.wait()
    assert st["state"] == "error" and "division" in st["error"]


def test_noise_generators():
    rng = np.random.default_rng(0)
    for k in ("white", "pink", "brown", "hum", "silence"):
        x = synth.noise(k, 15600, rng)
        assert x.shape == (15600,) and np.abs(x).max() <= 0.16


@pytest.mark.skipif(not synth.tts_available(), reason="cần macOS 'say'")
def test_synth_api_creates_samples(client):
    r = client.post("/api/synth", json={"labels": ["bat_dau", "_background_"], "per_label": 3})
    assert r.status_code == 202
    for _ in range(300):
        st = client.get("/api/jobs/current").json()
        if st["state"] != "running": break
        time.sleep(0.1)
    assert st["state"] == "done", st
    stats = client.get("/api/dataset/stats").json()["labels"]
    assert stats["bat_dau"]["synth"] == 3 and stats["_background_"]["synth"] == 3
    # luồng SSE phát lại toàn bộ sự kiện, kết thúc bằng 'end'
    body = client.get("/api/jobs/events").text
    assert '"type": "end"' in body

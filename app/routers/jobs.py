"""Theo dõi việc đang chạy nền (sinh dữ liệu / huấn luyện): trạng thái + luồng sự kiện SSE."""
import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..core import synth
from ..core.jobs import JobManager
from ..schemas import SynthRequest
from .deps import get_cfg, get_jobs, get_store

router = APIRouter(tags=["Việc chạy nền"])


@router.get("/jobs/current")
def current_job(since: int | None = None, jobs: JobManager = Depends(get_jobs)):
    return jobs.status(since) or {"state": "idle"}


@router.post("/jobs/cancel")
def cancel_job(jobs: JobManager = Depends(get_jobs)):
    return {"cancelled": jobs.cancel()}


@router.get("/jobs/events")
async def job_events(request: Request, since: int = 0, jobs: JobManager = Depends(get_jobs)):
    """Server-Sent Events: phát các sự kiện của job hiện tại tới khi job kết thúc."""
    async def stream():
        seq = since
        while True:
            st = jobs.status(seq)
            if st is None:
                yield "event: idle\ndata: {}\n\n"
                return
            for ev in st["events"]:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            seq = st["n_events"]
            if st["state"] != "running" or await request.is_disconnected():
                return
            await asyncio.sleep(0.25)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/synth", status_code=202)
def start_synth(body: SynthRequest, jobs: JobManager = Depends(get_jobs), store=Depends(get_store), cfg=Depends(get_cfg)):
    """Sinh dữ liệu tổng hợp bằng giọng Linh (chỉ chạy trên macOS)."""
    if not synth.tts_available():
        raise HTTPException(400, "Chỉ hỗ trợ trên macOS (cần lệnh 'say' với giọng Linh)")
    try:
        return jobs.start("synth", lambda ctx: synth.generate(store, cfg, ctx, body.labels, body.per_label, body.replace))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e

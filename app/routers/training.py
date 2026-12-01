from fastapi import APIRouter, Depends, HTTPException

from ..core import trainer
from ..core.jobs import JobManager
from ..core.registry import ModelRegistry
from ..schemas import TrainRequest
from .deps import get_cfg, get_jobs, get_registry, get_store

router = APIRouter(tags=["Huấn luyện"])


@router.post("/train", status_code=202)
def start_training(body: TrainRequest, jobs: JobManager = Depends(get_jobs), store=Depends(get_store),
                   registry: ModelRegistry = Depends(get_registry), cfg=Depends(get_cfg)):
    """Bắt đầu huấn luyện ở nền. Theo dõi tiến độ qua GET /api/jobs/events (SSE) hoặc /api/jobs/current."""
    # kiểm tra nhanh điều kiện dữ liệu trước khi chạy job (báo lỗi ngay cho người dùng)
    counts = store.stats()["labels"]
    short = [lb["name"] for lb in store.labels() if lb["kind"] == "command" and counts[lb["id"]]["total"] < trainer.MIN_PER_COMMAND]
    if short:
        raise HTTPException(400, f"Mỗi lệnh cần ít nhất {trainer.MIN_PER_COMMAND} mẫu. Còn thiếu: {', '.join(short)}")
    try:
        return jobs.start("train", lambda ctx: trainer.train(store, registry, cfg, body, ctx))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e

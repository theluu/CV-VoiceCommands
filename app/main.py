"""Điểm vào FastAPI: tạo app, gắn các router API và trang web tĩnh."""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .core.dataset import DatasetStore
from .core.inference import RecognizerCache
from .core.jobs import JobManager
from .core.registry import ModelRegistry
from .routers import jobs, labels, models, predict, samples, system, training

log = logging.getLogger("voicecmd")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    for d in (settings.data_dir, settings.models_dir, settings.cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Lệnh giọng nói tiếng Việt", version="0.1.0",
                  description="Tự dạy máy nhận lệnh giọng nói tiếng Việt. Huấn luyện bằng YAMNet + TensorFlow, nhận dạng bằng MediaPipe Audio Classifier.")
    app.state.settings = settings
    app.state.store = DatasetStore(settings.data_dir)
    app.state.jobs = JobManager()
    app.state.registry = ModelRegistry(settings.models_dir)
    app.state.recognizers = RecognizerCache()

    for r in (system.router, labels.router, samples.router, jobs.router, training.router, models.router, predict.router):
        app.include_router(r, prefix="/api")

    if settings.web_dir.exists():
        app.mount("/static", StaticFiles(directory=settings.web_dir), name="static")

        @app.middleware("http")
        async def revalidate_static(request, call_next):
            # luôn kiểm tra lại file giao diện (ETag) để trình duyệt không giữ bản JS cũ sau khi cập nhật
            resp = await call_next(request)
            if request.url.path.startswith("/static/"):
                resp.headers["Cache-Control"] = "no-cache"
            return resp

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(settings.web_dir / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()

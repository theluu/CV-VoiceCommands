import platform
import shutil

from fastapi import APIRouter, Depends

from ..config import Settings
from .deps import get_cfg

router = APIRouter(tags=["Hệ thống"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/info")
def info(cfg: Settings = Depends(get_cfg)):
    return {
        "sample_rate": cfg.sample_rate,
        "clip_samples": cfg.clip_samples,
        "clip_seconds": cfg.clip_seconds,
        "tts_available": platform.system() == "Darwin" and shutil.which("say") is not None,
        "tts_voice": cfg.tts_voice,
    }

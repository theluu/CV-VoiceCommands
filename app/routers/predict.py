import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from ..core.audio import AudioError, read_audio, resample
from ..core.inference import detect, smooth
from ..core.registry import ModelRegistry
from ..schemas import PredictResponse
from .deps import get_cfg, get_registry

router = APIRouter(tags=["Nhận dạng"])


@router.post("/predict", response_model=PredictResponse)
async def predict(request: Request, file: UploadFile = File(...), threshold: float = Form(0.6), hop: float = Form(0.25),
                  cooldown: float = Form(1.0), version: str | None = Form(None),
                  registry: ModelRegistry = Depends(get_registry), cfg=Depends(get_cfg)):
    """Nhận dạng lệnh trong một file âm thanh (dài bao nhiêu cũng được) bằng MediaPipe Audio Classifier.
    Trượt cửa sổ 0,975 s với bước 'hop' giây; trả về điểm từng cửa sổ và các lần phát lệnh."""
    v = version or registry.active()
    if not v:
        raise HTTPException(404, "Chưa có mô hình nào. Hãy huấn luyện trước.")
    info = registry.get(v)
    try:
        x, sr = read_audio(await file.read())
    except AudioError as e:
        raise HTTPException(422, str(e)) from e
    x = resample(x, sr, cfg.sample_rate)
    rec = request.app.state.recognizers.get(registry.model_path(v), cfg.sample_rate)
    raw = rec.sliding(x, cfg.clip_samples, max(1, int(hop * cfg.sample_rate)))
    names = {l["id"]: l["name"] for l in info["labels"]}
    commands = {l["id"] for l in info["labels"] if l["kind"] == "command"}
    windows = []
    for start, sc in raw:
        top = max(sc, key=sc.get)
        windows.append({"start": round(start / cfg.sample_rate, 3), "end": round((start + cfg.clip_samples) / cfg.sample_rate, 3),
                        "top": {"label": top, "name": names.get(top, top), "score": round(sc[top], 4)},
                        "scores": {k: round(s, 4) for k, s in sc.items()}})
    raw_scores = [(w["start"], w["scores"]) for w in windows]
    picked = detect(raw_scores, commands, threshold, cooldown)
    smoothed = smooth(raw_scores)
    detections = []
    for i in picked:
        sc = smoothed[i][1]; top = max(sc, key=sc.get)
        detections.append({**windows[i], "top": {"label": top, "name": names.get(top, top), "score": round(sc[top], 4)}})
    return {"model": v, "seconds": round(len(x) / cfg.sample_rate, 3), "windows": windows, "detections": detections}

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from ..core.registry import ModelRegistry, RegistryError
from .deps import get_registry

router = APIRouter(tags=["Mô hình"])


@router.get("/models")
def list_models(registry: ModelRegistry = Depends(get_registry)):
    return {"active": registry.active(), "models": registry.list()}


@router.get("/models/active")
def active_model(registry: ModelRegistry = Depends(get_registry)):
    v = registry.active()
    if not v:
        raise HTTPException(404, "Chưa có mô hình nào. Hãy huấn luyện trước.")
    return registry.get(v)


@router.get("/models/{version}")
def get_model(version: str, registry: ModelRegistry = Depends(get_registry)):
    try:
        return registry.get(version)
    except RegistryError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/models/{version}/model.tflite")
def download_model(version: str, registry: ModelRegistry = Depends(get_registry)):
    """File TFLite có metadata: dùng trực tiếp với MediaPipe Audio Classifier (web / Python / Android / iOS)."""
    try:
        return FileResponse(registry.model_path(version), media_type="application/octet-stream", filename=f"voice-commands-{version}.tflite")
    except RegistryError as e:
        raise HTTPException(404, str(e)) from e


@router.post("/models/{version}/activate")
def activate_model(version: str, registry: ModelRegistry = Depends(get_registry)):
    try:
        registry.activate(version)
    except RegistryError as e:
        raise HTTPException(404, str(e)) from e
    return {"active": version}


@router.delete("/models/{version}")
def delete_model(version: str, registry: ModelRegistry = Depends(get_registry)):
    try:
        registry.delete(version)
    except RegistryError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}

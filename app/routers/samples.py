from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..config import Settings
from ..core.audio import AudioError, prepare_clip, to_wav_bytes
from ..core.dataset import BACKGROUND, DatasetError, DatasetStore
from ..schemas import Sample
from .deps import get_cfg, get_store

router = APIRouter(tags=["Mẫu âm thanh"])
MAX_BYTES = 10 * 1024 * 1024


@router.get("/samples", response_model=list[Sample])
def list_samples(label: str | None = None, store: DatasetStore = Depends(get_store)):
    return sorted(store.samples(label), key=lambda s: -s["created"])


@router.post("/samples", response_model=Sample, status_code=201)
async def upload_sample(label: str = Form(...), file: UploadFile = File(...), session: str = Form("default"),
                        source: str = Form("record"), store: DatasetStore = Depends(get_store), cfg: Settings = Depends(get_cfg)):
    """Tải lên một đoạn âm thanh (WAV / FLAC / OGG). Server đổi về 16 kHz mono, cắt 0,975 s căn giữa tiếng nói."""
    if source not in ("record", "upload"):
        raise HTTPException(422, "source phải là record hoặc upload")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File quá lớn (tối đa 10 MB)")
    try:
        store.label(label)
        clip, meta = prepare_clip(data, cfg.sample_rate, cfg.clip_samples)
    except DatasetError as e:
        raise HTTPException(404, str(e)) from e
    except AudioError as e:
        raise HTTPException(422, str(e)) from e
    if label != BACKGROUND and meta["peak_dbfs"] < cfg.min_command_dbfs:
        raise HTTPException(422, f"Âm thanh quá nhỏ ({meta['peak_dbfs']} dBFS). Hãy nói to và gần micro hơn.")
    return store.add_sample(label, to_wav_bytes(clip, cfg.sample_rate), source=source, session=session,
                            dbfs=meta["dbfs"], peak_dbfs=meta["peak_dbfs"], note=file.filename or "")


@router.get("/samples/{sid}/audio")
def sample_audio(sid: str, store: DatasetStore = Depends(get_store)):
    try:
        return FileResponse(store.sample_path(sid), media_type="audio/wav")
    except DatasetError as e:
        raise HTTPException(404, str(e)) from e


@router.delete("/samples/{sid}")
def delete_sample(sid: str, store: DatasetStore = Depends(get_store)):
    try:
        store.delete_sample(sid)
    except DatasetError as e:
        raise HTTPException(404, str(e)) from e
    return {"ok": True}


@router.get("/dataset/stats")
def dataset_stats(store: DatasetStore = Depends(get_store)):
    return store.stats()

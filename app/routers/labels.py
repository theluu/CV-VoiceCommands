from fastapi import APIRouter, Depends, HTTPException

from ..core.dataset import DatasetError, DatasetStore
from ..schemas import Label, LabelCreate
from .deps import get_store

router = APIRouter(tags=["Nhãn (lệnh)"])


@router.get("/labels", response_model=list[Label])
def list_labels(store: DatasetStore = Depends(get_store)):
    return store.labels()


@router.post("/labels", response_model=Label, status_code=201)
def create_label(body: LabelCreate, store: DatasetStore = Depends(get_store)):
    try:
        return store.add_label(body.name, body.phrases)
    except DatasetError as e:
        raise HTTPException(409, str(e)) from e


@router.delete("/labels/{label_id}")
def delete_label(label_id: str, store: DatasetStore = Depends(get_store)):
    try:
        return {"deleted_samples": store.delete_label(label_id)}
    except DatasetError as e:
        raise HTTPException(400, str(e)) from e

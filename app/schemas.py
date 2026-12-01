"""Schema Pydantic cho API (hiển thị trong tài liệu OpenAPI tại /docs)."""
from pydantic import BaseModel, Field


class Label(BaseModel):
    id: str = Field(examples=["bat_dau"])
    name: str = Field(examples=["bắt đầu"])
    kind: str = Field(description="command | unknown | background")
    phrases: list[str] = []


class LabelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=40, examples=["bật đèn"])
    phrases: list[str] | None = Field(default=None, description="Các cách nói dùng khi sinh dữ liệu tổng hợp")


class Sample(BaseModel):
    id: str
    label: str
    source: str
    session: str
    created: float
    dbfs: float
    peak_dbfs: float
    note: str = ""


class SynthRequest(BaseModel):
    labels: list[str] | None = Field(default=None, description="Để trống: tất cả nhãn")
    per_label: int = Field(default=30, ge=1, le=300)
    replace: bool = Field(default=True, description="Xoá dữ liệu tổng hợp cũ trước khi tạo")


class TrainRequest(BaseModel):
    model_type: str = Field(default="cnn", pattern="^(cnn|embedding)$",
                            description="cnn: CNN trên phổ log-mel (chính xác hơn, mặc định); embedding: lớp đơn giản trên embedding YAMNet (train nhanh)")
    epochs: int = Field(default=80, ge=5, le=500)
    augment_per_sample: int = Field(default=4, ge=0, le=20, description="Số bản tăng cường cho mỗi mẫu")
    val_fraction: float = Field(default=0.2, ge=0.05, le=0.5)
    learning_rate: float = Field(default=2e-3, gt=0, le=0.1)
    use_synth: bool = Field(default=True, description="Dùng cả dữ liệu tổng hợp (giọng Linh)")
    quantize: bool = Field(default=False, description="Lượng tử hoá dynamic-range (mô hình nhỏ hơn)")
    seed: int = 0


class Prediction(BaseModel):
    label: str
    name: str
    score: float


class WindowResult(BaseModel):
    start: float
    end: float
    top: Prediction
    scores: dict[str, float]


class PredictResponse(BaseModel):
    model: str
    seconds: float
    windows: list[WindowResult]
    detections: list[WindowResult]

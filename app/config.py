"""Cấu hình ứng dụng (đọc từ biến môi trường tiền tố VC_, ví dụ VC_DATA_DIR)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VC_")

    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "models"
    cache_dir: Path = ROOT / ".cache"
    web_dir: Path = ROOT / "web"

    sample_rate: int = 16000
    clip_samples: int = 15600            # 0,975 s: đúng cửa sổ đầu vào của YAMNet
    min_command_dbfs: float = -45.0      # mẫu lệnh nhỏ hơn mức này coi là im lặng

    yamnet_url: str = "https://tfhub.dev/google/yamnet/1"
    tts_voice: str = "Linh"              # giọng tiếng Việt có sẵn trên macOS

    @property
    def clip_seconds(self) -> float:
        return self.clip_samples / self.sample_rate


@lru_cache
def get_settings() -> Settings:
    return Settings()

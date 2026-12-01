import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.audio import to_wav_bytes
from app.main import create_app


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models", cache_dir=tmp_path / "cache")


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def tone(freq=440.0, seconds=0.5, sr=16000, amp=0.5, pad_before=0.0, pad_after=0.0):
    """Một đoạn sóng sin có khoảng lặng trước / sau (giả lập một tiếng nói ngắn)."""
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * freq * t)
    return np.concatenate([np.zeros(int(pad_before * sr)), x, np.zeros(int(pad_after * sr))]).astype(np.float32)


def wav(x, sr=16000):
    return to_wav_bytes(x, sr)

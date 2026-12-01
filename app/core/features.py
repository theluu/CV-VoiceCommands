"""Đặc trưng âm thanh từ YAMNet (TF Hub):
- log-mel: phổ 96 khung × 64 dải tần (phần xử lý đầu vào của YAMNet), dùng cho CNN nhận lệnh (mặc định);
- embedding: vector 1024 chiều (trung bình theo khung), dùng cho lớp phân loại đơn giản."""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("voicecmd.features")
_models: dict[str, object] = {}
_lock = threading.Lock()


def load_yamnet(url: str):
    """Nạp YAMNet một lần cho cả tiến trình (lần đầu cần mạng để tải ~15 MB)."""
    with _lock:
        if url not in _models:
            import tensorflow_hub as hub
            log.info("Đang nạp YAMNet từ %s", url)
            _models[url] = hub.load(url)
        return _models[url]


MAX_GAIN_FLOOR = 0.01   # biên độ đỉnh nhỏ nhất được khuếch đại (tối đa ×50 ≈ +34 dB)
TARGET_PEAK = 0.5


def normalize_tf(waveform):
    """Chuẩn hoá âm lượng theo biên độ đỉnh (nằm TRONG mô hình xuất ra, nên trình duyệt / server / lúc train giống hệt nhau).
    Nhờ vậy mô hình không thể dựa vào độ to nhỏ (micro thật thường nhỏ hơn giọng tổng hợp ~30 dB)."""
    import tensorflow as tf
    peak = tf.reduce_max(tf.abs(waveform))
    return waveform * (TARGET_PEAK / tf.maximum(peak, MAX_GAIN_FLOOR))


class YamnetEmbedder:
    dim = 1024

    def __init__(self, url: str, cache_dir: Path | None = None):
        self.url = url
        self.cache_dir = Path(cache_dir) / "emb" if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model(self):
        return load_yamnet(self.url)

    def features(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(embedding [1024], log-mel [khung, 64])."""
        import tensorflow as tf
        _, emb, spec = self.model(normalize_tf(tf.constant(x, tf.float32)))
        return tf.reduce_mean(emb, axis=0).numpy(), spec.numpy()

    def features_cached(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Có cache theo nội dung âm thanh (dùng cho mẫu gốc; bản tăng cường thì tính mới mỗi lần)."""
        if not self.cache_dir:
            return self.features(x)
        key = hashlib.sha1(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()
        p = self.cache_dir / f"{key}.n1.npz"     # n1: đặc trưng sau chuẩn hoá âm lượng
        if p.exists():
            d = np.load(p)
            return d["emb"], d["spec"]
        emb, spec = self.features(x)
        np.savez(p, emb=emb, spec=spec)
        return emb, spec

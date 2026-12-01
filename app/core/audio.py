"""Xử lý âm thanh: đọc, đổi về 16 kHz mono, căn giữa tiếng nói trong cửa sổ cố định, ghi WAV."""
from __future__ import annotations

import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class AudioError(ValueError):
    """Không đọc được hoặc không xử lý được âm thanh."""


def read_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Đọc WAV / FLAC / OGG từ bytes. Trả về (mẫu float32 trong -1..1, tần số)."""
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:  # soundfile báo lỗi rất đa dạng
        raise AudioError(f"Không đọc được file âm thanh: {e}") from e
    if x.size == 0:
        raise AudioError("File âm thanh rỗng")
    return x.mean(axis=1), int(sr)


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Đổi tần số lấy mẫu (lọc chống chồng phổ bằng resample_poly)."""
    if sr == target:
        return x.astype(np.float32, copy=False)
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def frame_energy(x: np.ndarray, frame: int) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.array([float(np.mean(x ** 2))]) if len(x) else np.zeros(1)
    return (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)


def center_clip(x: np.ndarray, n: int, sr: int = 16000) -> np.ndarray:
    """Cắt / đệm về đúng n mẫu, căn giữa phần có năng lượng cao (tiếng nói)."""
    if len(x) == 0:
        return np.zeros(n, np.float32)
    frame = max(1, sr // 50)                      # khung 20 ms
    e = frame_energy(x, frame)
    loud = np.where(e >= e.max() * 0.1)[0] if e.max() > 0 else np.array([len(e) // 2])
    center = int(((loud.min() + loud.max() + 1) / 2) * frame)   # giữa đoạn có tiếng
    start = center - n // 2
    out = np.zeros(n, np.float32)
    src0, src1 = max(0, start), min(len(x), start + n)
    out[src0 - start: src1 - start] = x[src0:src1]
    return out


def dbfs(x: np.ndarray) -> float:
    """Mức âm lượng trung bình (dBFS). Im lặng hoàn toàn = -120."""
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(r) if r > 1e-6 else -120.0


def peak_dbfs(x: np.ndarray, sr: int = 16000) -> float:
    """Mức của khung 20 ms to nhất: phản ánh tiếng nói tốt hơn mức trung bình cả đoạn."""
    e = frame_energy(x, max(1, sr // 50))
    m = float(e.max()) if len(e) else 0.0
    return 10 * np.log10(m) if m > 1e-12 else -120.0


def to_wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def prepare_clip(data: bytes, sr_out: int, n: int) -> tuple[np.ndarray, dict]:
    """Từ file tải lên → đoạn chuẩn (sr_out Hz, mono, n mẫu, căn giữa). Kèm thông tin đo được."""
    x, sr = read_audio(data)
    x = resample(x, sr, sr_out)
    original = len(x) / sr_out
    clip = center_clip(x, n, sr_out)
    return clip, {"source_sr": sr, "source_seconds": round(original, 3), "dbfs": round(dbfs(clip), 1), "peak_dbfs": round(peak_dbfs(clip, sr_out), 1)}

"""Tăng cường dữ liệu âm thanh: tốc độ / cao độ, dịch thời gian, âm lượng, trộn tiếng nền."""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

from .audio import center_clip


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def fragment(x: np.ndarray, rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """Giữ lại một mảnh 30–45% phần có tiếng của một lệnh (đầu hoặc cuối), phần còn lại im lặng.
    Dùng làm mẫu 'từ khác': cửa sổ chỉ thấy nửa từ thì không được coi là lệnh."""
    hop = sr // 100
    e = np.array([np.mean(x[i:i + hop] ** 2) for i in range(0, len(x) - hop, hop)])
    loud = np.where(e >= 0.1 * e.max())[0] if e.max() > 0 else np.array([0])
    a, b = loud[0] * hop, (loud[-1] + 1) * hop
    keep = int((b - a) * rng.uniform(0.3, 0.45))
    y = np.zeros_like(x)
    if rng.random() < 0.5:
        y[a:a + keep] = x[a:a + keep]
    else:
        y[b - keep:b] = x[b - keep:b]
    return np.roll(y, int(rng.integers(-len(x) // 4, len(x) // 4))).astype(np.float32)


def augment(x: np.ndarray, rng: np.random.Generator, noises: list[np.ndarray] | None = None, *, sr: int = 16000,
            is_background: bool = False) -> np.ndarray:
    n = len(x)
    y = x.astype(np.float32, copy=True)
    if not is_background:
        f = rng.uniform(0.9, 1.1)                                   # nhanh / chậm ±10% (đổi cả cao độ)
        y = center_clip(resample_poly(y, 100, int(round(100 * f))).astype(np.float32), n, sr)
        shift = int(rng.integers(-int(0.12 * sr), int(0.12 * sr)))  # lệch thời gian ±0,12 s
        y = np.roll(y, shift)
        if shift > 0: y[:shift] = 0
        elif shift < 0: y[shift:] = 0
    y *= rng.uniform(0.35, 1.3)                                      # to / nhỏ
    if noises and rng.random() < 0.8:                               # trộn tiếng nền ở SNR 5–30 dB
        nz = noises[int(rng.integers(len(noises)))]
        nz = np.roll(nz, int(rng.integers(len(nz))))[:n]
        if is_background:
            y = y + nz * rng.uniform(0.3, 1.5)
        else:
            snr = rng.uniform(5, 30)
            y = y + nz * (_rms(y) / (_rms(nz) * 10 ** (snr / 20)))
    else:
        y = y + rng.normal(0, rng.uniform(0.0005, 0.005), n).astype(np.float32)
    return np.clip(y, -1, 1).astype(np.float32)

"""Nhận dạng phía server bằng MediaPipe Audio Classifier (đúng mô hình mà trình duyệt dùng)."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import audio as mp_audio
from mediapipe.tasks.python.components.containers import audio_data as mp_audio_data


class Recognizer:
    def __init__(self, model_path: Path, sample_rate: int = 16000):
        self.model_path, self.sample_rate = Path(model_path), sample_rate
        opts = mp_audio.AudioClassifierOptions(base_options=BaseOptions(model_asset_path=str(model_path)), max_results=-1)
        self._clf = mp_audio.AudioClassifier.create_from_options(opts)
        self._lock = threading.Lock()

    def scores(self, clip: np.ndarray) -> dict[str, float]:
        """Điểm từng lớp cho một cửa sổ (đúng độ dài đầu vào của mô hình)."""
        with self._lock:
            res = self._clf.classify(mp_audio_data.AudioData.create_from_array(clip.astype(np.float32), self.sample_rate))
        cats = res[0].classifications[0].categories
        return {c.category_name: float(c.score) for c in cats}

    def sliding(self, x: np.ndarray, n: int, hop: int) -> list[tuple[int, dict[str, float]]]:
        """Trượt cửa sổ n mẫu, bước hop mẫu trên đoạn dài. Đoạn ngắn hơn cửa sổ thì đệm ở giữa."""
        if len(x) <= n:
            pad = np.zeros(n, np.float32); off = (n - len(x)) // 2; pad[off:off + len(x)] = x
            return [(0, self.scores(pad))]
        return [(s, self.scores(x[s:s + n])) for s in range(0, len(x) - n + 1, hop)]

    def close(self):
        self._clf.close()


class RecognizerCache:
    """Giữ một Recognizer cho mô hình đang dùng; tự nạp lại khi đổi mô hình."""

    def __init__(self):
        self._key, self._rec = None, None
        self._lock = threading.Lock()

    def get(self, model_path: Path, sample_rate: int) -> Recognizer:
        with self._lock:
            key = (str(model_path), model_path.stat().st_mtime)
            if key != self._key:
                if self._rec:
                    self._rec.close()
                self._rec, self._key = Recognizer(model_path, sample_rate), key
            return self._rec


def smooth(windows: list[tuple[float, dict[str, float]]]) -> list[tuple[float, dict[str, float]]]:
    """Trung bình điểm của mỗi cửa sổ với cửa sổ liền trước (giống phía trình duyệt).
    Một cửa sổ lẻ loi rơi vào ranh giới giữa hai từ sẽ không đủ điểm để phát lệnh."""
    out, prev = [], None
    for t, sc in windows:
        out.append((t, {k: (v + prev.get(k, 0.0)) / 2 for k, v in sc.items()} if prev else sc))
        prev = sc
    return out


def detect(windows: list[tuple[float, dict[str, float]]], commands: set[str], threshold: float, cooldown: float) -> list[int]:
    """Chọn các cửa sổ phát lệnh từ chuỗi kết quả trượt cửa sổ.

    - Điểm được làm mượt (trung bình với cửa sổ liền trước).
    - Cửa sổ ứng viên: lớp điểm cao nhất là một lệnh và điểm ≥ ngưỡng.
    - Cùng một lệnh kéo dài qua nhiều cửa sổ liên tiếp → gộp thành 1 lần (lấy cửa sổ điểm cao nhất).
    - Hai lần phát lệnh cách nhau ít nhất 'cooldown' giây.
    Trả về chỉ số các cửa sổ được chọn."""
    events: list[list] = []          # [nhãn, chỉ số cửa sổ tốt nhất, thời điểm cửa sổ cuối của chuỗi]
    windows = smooth(windows)
    for i, (t, sc) in enumerate(windows):
        lab = max(sc, key=sc.get)
        if lab not in commands or sc[lab] < threshold:
            continue
        if events and events[-1][0] == lab and t - events[-1][2] <= cooldown:
            if sc[lab] > windows[events[-1][1]][1][lab]:
                events[-1][1] = i
            events[-1][2] = t
            continue
        if events and t - windows[events[-1][1]][0] < cooldown:
            continue
        events.append([lab, i, t])
    return [e[1] for e in events]

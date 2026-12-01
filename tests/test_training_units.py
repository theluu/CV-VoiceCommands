import numpy as np
import pytest

from app.core.inference import detect
from app.core.registry import ModelRegistry, RegistryError
from app.core.trainer import _metrics, split_by_session


def _items(label, sessions, per):
    return [{"id": f"{label}{s}{i}", "label": label, "session": f"s{s}"} for s in range(sessions) for i in range(per)]


def test_split_by_session_keeps_sessions_apart_and_train_nonempty():
    items = _items("a", 5, 4) + _items("b", 1, 10) + _items("c", 1, 1)
    tr, va, mode = split_by_session(items, 0.2, np.random.default_rng(0))
    assert len(tr) + len(va) == len(items)
    tr_s = {(s["label"], s["session"]) for s in tr if s["label"] == "a"}
    va_s = {(s["label"], s["session"]) for s in va if s["label"] == "a"}
    assert tr_s and va_s and not (tr_s & va_s)              # không có phiên nào nằm ở cả hai tập
    assert sum(s["label"] == "b" for s in va) == 2          # một phiên: chia ngẫu nhiên 20%
    assert all(s["label"] != "c" for s in va)               # 1 mẫu: chỉ để huấn luyện
    assert mode == "random+session"


def test_split_real_single_big_session_is_shared():
    synth = [{"id": f"s{i}", "label": "a", "session": f"synth-{i % 8}", "source": "synth"} for i in range(30)]
    real = [{"id": f"r{i}", "label": "a", "session": "rec-1", "source": "record"} for i in range(44)]
    tr, va, _ = split_by_session(synth + real, 0.2, np.random.default_rng(3))
    n_real_val = sum(s["source"] == "record" for s in va)
    assert 0 < n_real_val < 44 and sum(s["source"] == "record" for s in tr) >= 30


def test_metrics_counts_false_accepts():
    classes = ["_background_", "_unknown_", "go", "stop"]
    y = np.array([2, 3, 1, 0])
    probs = np.array([[0, 0, 0.9, 0.1], [0, 0, 0.2, 0.8], [0, 0.1, 0.85, 0.05], [0.9, 0, 0.1, 0]])
    m = _metrics(y, probs, classes, {"go", "stop"})
    assert m["accuracy"] == 0.75
    assert m["command_recall"] == 1.0
    assert m["false_accept_rate"] == 0.5                      # 'từ khác' bị nhận thành 'go'
    assert m["confusion"][1][2] == 1


def test_detect_merges_consecutive_windows_and_cooldown():
    w = lambda lab, s: {"_unknown_": 1 - s, lab: s}
    windows = [(0.0, w("go", 0.3)), (0.25, w("go", 0.7)), (0.5, w("go", 0.95)), (0.75, w("go", 0.75)),  # một lần "go"
               (1.0, w("stop", 0.8)), (1.25, w("stop", 0.9)),                                         # quá gần → bỏ
               (2.5, w("stop", 0.95)), (2.75, w("stop", 0.9)),                                        # một lần "stop"
               (4.0, w("go", 0.9))]                                                                   # cửa sổ lẻ loi → bỏ
    picked = detect(windows, {"go", "stop"}, 0.6, 1.0)
    assert picked == [3, 6]                                   # cửa sổ có điểm (đã làm mượt) cao nhất của mỗi lần


def test_registry_versions_and_active(tmp_path):
    r = ModelRegistry(tmp_path)
    v1 = r.next_version(); r.save(v1, b"tflite1", [{"id": "a", "name": "A", "kind": "command"}], {"metrics": {}})
    v2 = r.next_version(); assert v2.startswith("v002")
    r.save(v2, b"tflite2", [], {"metrics": {}}, activate=False)
    assert r.active() == v1 and [m["version"] for m in r.list()] == [v2, v1]
    with pytest.raises(RegistryError):
        r.delete(v1)                                         # đang dùng
    r.activate(v2); r.delete(v1)
    assert r.active() == v2 and r.model_path(v2).read_bytes() == b"tflite2"

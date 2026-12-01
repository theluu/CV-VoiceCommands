"""Kiểm thử tích hợp: dữ liệu giọng Linh → huấn luyện qua API → MediaPipe nhận đúng → API /predict.
Chậm (~1–2 phút) và cần macOS + mạng lần đầu (tải YAMNet)."""
import time

import numpy as np
import pytest

from app.core import synth
from app.core.audio import to_wav_bytes

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not synth.tts_available(), reason="cần macOS 'say'")]


def _wait(client, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get("/api/jobs/current").json()
        if st["state"] != "running":
            return st
        time.sleep(0.5)
    raise TimeoutError


def test_end_to_end(client):
    assert client.post("/api/synth", json={"per_label": 24}).status_code == 202
    assert _wait(client)["state"] == "done"
    r = client.post("/api/train", json={"model_type": "cnn", "epochs": 80, "augment_per_sample": 3})
    assert r.status_code == 202, r.text
    st = _wait(client)
    assert st["state"] == "done", st.get("error")
    m = st["result"]["metrics"]
    assert m["accuracy"] >= 0.8, m
    assert m["mediapipe_accuracy"] >= 0.8, m                 # MediaPipe chạy đúng mô hình đã xuất
    models = client.get("/api/models").json()
    v = models["active"]
    assert v == st["result"]["version"]
    blob = client.get(f"/api/models/{v}/model.tflite").content
    assert len(blob) > 100_000 and b"TFL3" in blob[:16]

    # đoạn 7 giây: "bắt đầu" – "dừng lại" – "xin chào" (không phải lệnh) – "kết thúc" sát ngay sau
    sr = 16000
    x = np.zeros(sr * 7, np.float32)
    for t, text in [(0.6, "bắt đầu"), (2.4, "dừng lại"), (4.0, "xin chào"), (5.4, "kết thúc")]:
        a = synth.say(text, "Linh", 180, sr)
        x[int(t * sr):int(t * sr) + len(a)] += a
    r = client.post("/api/predict", files={"file": ("long.wav", to_wav_bytes(x, sr), "audio/wav")}, data={"threshold": "0.5"})
    assert r.status_code == 200, r.text
    dets = [d["top"]["label"] for d in r.json()["detections"]]
    assert dets == ["bat_dau", "dung_lai", "ket_thuc"], r.json()["detections"]

    # âm lượng không được ảnh hưởng: cùng đoạn đó nhưng nhỏ đi 30 dB (giống micro thật)
    r = client.post("/api/predict", files={"file": ("quiet.wav", to_wav_bytes(x * 10 ** (-30 / 20), sr), "audio/wav")}, data={"threshold": "0.5"})
    assert [d["top"]["label"] for d in r.json()["detections"]] == ["bat_dau", "dung_lai", "ket_thuc"], r.json()["detections"]

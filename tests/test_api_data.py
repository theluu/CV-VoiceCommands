from tests.conftest import tone, wav


def test_health_and_info(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    info = client.get("/api/info").json()
    assert info["clip_samples"] == 15600 and info["sample_rate"] == 16000


def test_labels_crud(client):
    ids = [l["id"] for l in client.get("/api/labels").json()]
    assert {"_unknown_", "_background_", "bat_dau"} <= set(ids)
    r = client.post("/api/labels", json={"name": "Bật đèn"})
    assert r.status_code == 201 and r.json()["id"] == "bat_den"
    assert client.post("/api/labels", json={"name": "bật đèn"}).status_code == 409
    assert client.delete("/api/labels/_unknown_").status_code == 400
    assert client.delete("/api/labels/bat_den").status_code == 200


def test_upload_sample_flow(client):
    data = wav(tone(seconds=0.4, sr=48000, pad_before=0.6, pad_after=0.4), sr=48000)
    r = client.post("/api/samples", data={"label": "bat_dau", "session": "s1"}, files={"file": ("a.wav", data, "audio/wav")})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    audio = client.get(f"/api/samples/{sid}/audio")
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    # file lưu đã chuẩn hoá: 16 kHz, 15600 mẫu
    import io, soundfile as sf
    x, sr = sf.read(io.BytesIO(audio.content))
    assert sr == 16000 and len(x) == 15600
    assert client.get("/api/dataset/stats").json()["labels"]["bat_dau"]["total"] == 1
    assert client.delete(f"/api/samples/{sid}").status_code == 200
    assert client.get("/api/samples").json() == []


def test_upload_rejects_silence_and_bad_label(client):
    silent = wav(tone(amp=0.0005, seconds=0.5))
    r = client.post("/api/samples", data={"label": "bat_dau"}, files={"file": ("s.wav", silent, "audio/wav")})
    assert r.status_code == 422 and "quá nhỏ" in r.json()["detail"]
    # tiếng nền thì được phép nhỏ
    assert client.post("/api/samples", data={"label": "_background_"}, files={"file": ("s.wav", silent, "audio/wav")}).status_code == 201
    assert client.post("/api/samples", data={"label": "khong_co"}, files={"file": ("s.wav", silent, "audio/wav")}).status_code == 404
    assert client.post("/api/samples", data={"label": "bat_dau"}, files={"file": ("x.wav", b"garbage", "audio/wav")}).status_code == 422

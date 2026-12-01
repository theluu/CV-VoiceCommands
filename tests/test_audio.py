import numpy as np
import pytest

from app.core.audio import AudioError, center_clip, dbfs, peak_dbfs, prepare_clip, read_audio, resample
from tests.conftest import tone, wav


def test_read_and_resample_roundtrip():
    x, sr = read_audio(wav(tone(seconds=1.0, sr=48000), sr=48000))
    assert sr == 48000 and len(x) == 48000
    y = resample(x, 48000, 16000)
    assert len(y) == 16000
    # tần số 440 Hz giữ nguyên sau khi đổi tần số lấy mẫu
    spec = np.abs(np.fft.rfft(y))
    assert abs(np.argmax(spec) * 16000 / len(y) - 440) < 3


def test_read_rejects_garbage():
    with pytest.raises(AudioError):
        read_audio(b"not audio at all")


def test_center_clip_centers_the_loud_part():
    # tiếng nói 0,3 s nằm sát cuối một đoạn 2 s
    x = tone(seconds=0.3, pad_before=1.6, pad_after=0.1)
    clip = center_clip(x, 15600)
    assert len(clip) == 15600
    e = np.abs(clip)
    loud = np.where(e > 0.1)[0]
    mid = (loud.min() + loud.max()) / 2
    assert abs(mid - 7800) < 400          # nằm giữa cửa sổ


def test_center_clip_pads_short_audio():
    clip = center_clip(tone(seconds=0.2), 15600)
    assert len(clip) == 15600 and np.abs(clip[:2000]).max() == 0


def test_levels():
    assert dbfs(np.zeros(100)) == -120.0
    x = tone(amp=0.5, seconds=0.1, pad_before=0.9)
    assert peak_dbfs(x) > dbfs(x) + 5     # tiếng ngắn: mức đỉnh cao hơn mức trung bình nhiều


def test_prepare_clip_from_stereo_44k():
    import soundfile as sf, io
    x = tone(seconds=0.4, sr=44100, pad_before=0.5, pad_after=0.5)
    buf = io.BytesIO(); sf.write(buf, np.stack([x, x], 1), 44100, format="WAV")
    clip, meta = prepare_clip(buf.getvalue(), 16000, 15600)
    assert clip.shape == (15600,) and meta["source_sr"] == 44100 and meta["peak_dbfs"] > -10

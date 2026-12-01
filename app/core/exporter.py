"""Xuất mô hình: YAMNet + lớp phân loại → TFLite (input [15600] float32) + metadata MediaPipe Audio Classifier."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from mediapipe.tasks.metadata import metadata_schema_py_generated as _fb
from mediapipe.tasks.python.metadata.metadata_writers import metadata_info, metadata_writer

from .features import normalize_tf


class _AudioInputMd(metadata_info.TensorMd):
    """Metadata cho đầu vào âm thanh (MediaPipe đọc tần số lấy mẫu + số kênh từ đây).

    Thư viện metadata của MediaPipe có kiểu AudioProperties nhưng chưa có hàm tiện ích để điền,
    nên lớp này điền sampleRate / channels sau khi lớp cha tạo cấu trúc."""

    def __init__(self, sample_rate: int, channels: int = 1):
        super().__init__(name="audio_clip", description=f"Sóng âm {sample_rate} Hz, {channels} kênh, float32 trong -1..1",
                         content_type=_fb.ContentProperties.AudioProperties)
        self.sample_rate, self.channels = sample_rate, channels

    def create_metadata(self):
        t = super().create_metadata()
        t.content.contentProperties.sampleRate = self.sample_rate
        t.content.contentProperties.channels = self.channels
        return t


class _FullModel(tf.Module):
    """Sóng âm → YAMNet → (log-mel hoặc embedding) → lớp phân loại. Phần YAMNet không dùng tới sẽ bị cắt khi chuyển đổi."""

    def __init__(self, yamnet, head, n, feature: str):
        super().__init__()
        self.yamnet, self.head, self.feature = yamnet, head, feature
        self.serve = tf.function(self._serve, input_signature=[tf.TensorSpec([n], tf.float32, name="audio_clip")])

    def _serve(self, waveform):
        _, emb, spec = self.yamnet(normalize_tf(waveform))
        x = spec[tf.newaxis] if self.feature == "logmel" else tf.reduce_mean(emb, axis=0, keepdims=True)
        return {"scores": self.head(x, training=False)}


def export_tflite(yamnet, head, label_ids: list[str], *, sample_rate: int, clip_samples: int, feature: str = "logmel",
                  quantize: bool = False, name: str = "voice_commands_vi", description: str = "") -> bytes:
    module = _FullModel(yamnet, head, clip_samples, feature)
    conv = tf.lite.TFLiteConverter.from_concrete_functions([module.serve.get_concrete_function()], module)
    if quantize:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]       # lượng tử hoá dynamic-range (trọng số int8)
    raw = conv.convert()
    w = metadata_writer.MetadataWriter.create(bytearray(raw)).add_general_info(name, description or "Nhận lệnh giọng nói tiếng Việt")
    w._input_mds.append(_AudioInputMd(sample_rate))           # thêm đầu vào âm thanh (xem _AudioInputMd)
    w.add_classification_output(metadata_writer.Labels().add(label_ids), name="scores")
    model, _ = w.populate()
    return bytes(model)

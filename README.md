# 🎙️ Lệnh giọng nói tiếng Việt — tự huấn luyện với MediaPipe

Ứng dụng web giúp **tự huấn luyện bộ nhận lệnh giọng nói tiếng Việt** cho giọng của bạn (ví dụ “bắt đầu”, “dừng lại”, “tiếp tục”, “kết thúc”), sau đó chạy **ngay trong trình duyệt** bằng **MediaPipe Audio Classifier**. Âm thanh khi nhận lệnh không rời khỏi máy.

- **Backend:** FastAPI (dữ liệu, huấn luyện chạy nền, theo dõi tiến độ qua SSE, quản lý phiên bản mô hình, nhận dạng file).
- **Mô hình:** YAMNet (Google, đóng băng) → phổ log-mel 96×64 → CNN nhỏ khoảng 24 nghìn tham số → xuất `.tflite` **kèm metadata MediaPipe** (nhãn, 16 kHz, mono). File nặng khoảng 0,17 MB.
- **Frontend:** HTML/JS thuần: thu âm, tự cắt từng câu (VAD), biểu đồ huấn luyện trực tiếp, ma trận nhầm lẫn, nghe micro thời gian thực, demo đồng hồ bấm giờ điều khiển bằng giọng nói.

| Thu âm & dữ liệu | Huấn luyện trực tiếp |
|---|---|
| ![](docs/img/data.png) | ![](docs/img/train.png) |
| **Mô hình & đánh giá** | **Thử nghiệm** |
| ![](docs/img/models.png) | ![](docs/img/test.png) |

## Chạy

```bash
conda env create -f environment.yml && conda activate voicecmd   # Python 3.11, TensorFlow 2.15, MediaPipe 0.10.21
make run                     # http://localhost:8050  (API docs: /docs)
make synth                   # (tuỳ chọn, macOS) sinh dữ liệu giọng "Linh" + huấn luyện mô hình đầu tiên
make test                    # test nhanh;  make test-all  gồm cả test tích hợp (~3 phút)
```

Lần đầu chạy cần mạng để tải YAMNet từ TF Hub (khoảng 15 MB).

## Quy trình

1. **Lệnh & dữ liệu:** thêm lệnh, bấm micro và đọc lệnh nhiều lần. Mỗi câu được tự cắt thành một mẫu 0,975 s. Ngoài các lệnh, hãy thu cả **“Từ khác”** (câu bất kỳ) và **“Tiếng nền”**. Trên macOS có thể sinh nhanh dữ liệu tổng hợp bằng giọng đọc Linh.
2. **Huấn luyện** (1–5 phút): tăng cường dữ liệu (nhanh/chậm ±10%, lệch thời gian, to/nhỏ, trộn tiếng nền ở SNR 5–30 dB, “mảnh lệnh” → từ khác). Tập kiểm định được chia **theo phiên thu**, tách riêng giọng thật và giọng tổng hợp. Sau khi xuất, mô hình được **chạy lại bằng MediaPipe** để chắc chắn file `.tflite` cho kết quả giống Keras.
3. **Mô hình:** precision/recall từng nhãn, ma trận nhầm lẫn, tỉ lệ nhận nhầm (false accept), độ chính xác trên giọng thật. Có thể tải `.tflite` và đổi qua lại giữa các phiên bản.
4. **Thử nghiệm / Demo:** MediaPipe tasks-audio (WebAssembly) chạy cửa sổ 0,975 s, trượt mỗi 0,25 s, lấy trung bình 2 cửa sổ, áp ngưỡng và thời gian chờ. Phía server dùng cùng thuật toán cho file ghi âm dài (`POST /api/predict`).

## Dùng mô hình ở nơi khác

```python
from mediapipe.tasks.python import BaseOptions, audio
from mediapipe.tasks.python.components.containers import audio_data
clf = audio.AudioClassifier.create_from_options(audio.AudioClassifierOptions(
    base_options=BaseOptions(model_asset_path="voice-commands-v004.tflite"), max_results=3))
res = clf.classify(audio_data.AudioData.create_from_array(samples_16k_float32, 16000))
```

## Kết quả đo được

| Thí nghiệm | Kết quả |
|---|---|
| So sánh đầu mô hình (giọng Linh, 6 lớp, kiểm định theo tốc độ đọc) | embedding YAMNet + Dense **89,8%** · **CNN log-mel 98,3%** · kết hợp 81,4% |
| Mô hình chỉ học giọng tổng hợp, thử trên 44 câu “bắt đầu” giọng thật | **0/44**: giọng máy không thay được giọng người |
| Thêm giọng thật vào huấn luyện, thử trên mẫu thật giữ riêng | **9/9** |
| Mô hình chạy trong trình duyệt (MediaPipe WASM) | khớp 24/24 với Python, **3–9 ms** mỗi lần chấm |
| Đoạn 7 s “bắt đầu · dừng lại · xin chào · kết thúc” | phát hiện đúng 3 lệnh, không nhận nhầm “xin chào” (nhờ làm mượt 2 cửa sổ) |

> ⚠️ Tập kiểm định còn nhỏ (vài chục mẫu) nên 100% chưa có nghĩa là hoàn hảo. Hãy thu **giọng thật cho mọi nhãn** (≥ 20 mẫu/lệnh, ở vài nơi khác nhau) để mô hình dùng được thực tế. Ứng dụng sẽ cảnh báo nếu giọng thật chỉ có ở một vài nhãn.

## Cấu trúc

```
app/
  main.py, config.py, schemas.py
  core/  audio · dataset · synth · jobs · features · augment · trainer · exporter · registry · inference
  routers/  system · labels · samples · jobs · training · models · predict
web/   index.html · style.css · js/{app, api, audio, detector, charts, util}.js · js/pages/*.js
tests/ 23 test (pytest), gồm test tích hợp end-to-end: tạo dữ liệu → huấn luyện qua API → MediaPipe → /predict
docs/PLAN.md   kế hoạch & thiết kế
```

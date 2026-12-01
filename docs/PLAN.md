# Kế hoạch: Nhận lệnh giọng nói tiếng Việt (MediaPipe + FastAPI)

## 1. Mục tiêu

Một ứng dụng web cho phép người dùng **tự dạy máy nhận các lệnh giọng nói tiếng Việt** ("bắt đầu", "dừng lại", "tiếp tục", "kết thúc"...) rồi dùng các lệnh đó để điều khiển ứng dụng khác. Toàn bộ chạy trên máy của người dùng.

- **Huấn luyện**: server FastAPI (Python, TensorFlow).
- **Nhận dạng**: **MediaPipe Audio Classifier** chạy mô hình tự train:
  - trong **trình duyệt**, nghe micro theo thời gian thực;
  - trên **server**, chấm file ghi âm.

## 2. Kết quả khảo sát (đã kiểm chứng)

| Câu hỏi | Kết quả |
|---|---|
| MediaPipe Model Maker còn huấn luyện âm thanh không? | **Không.** Bản mới nhất 0.2.1.4 (4/2024) chỉ còn `text` và `vision`; trang hướng dẫn audio trả về 404 |
| Audio Classifier có sẵn (YAMNet) có hiểu tiếng Việt không? | Không. Nó phân loại 521 **loại âm thanh**, không phân biệt được từng từ |
| Có chạy được mô hình tự train bằng MediaPipe Audio Classifier không? | **Có**, đã thử: YAMNet + lớp phân loại → TFLite → metadata ghi bằng `mediapipe.tasks...metadata_writers` → `AudioClassifier` nhận đúng 4/4 lệnh |
| `tflite-support` (bộ ghi metadata cũ)? | Không cài chung được với MediaPipe (xung đột protobuf) → **tự ghi metadata âm thanh** bằng `metadata_info.TensorMd` + `AudioProperties` |
| Dữ liệu tiếng Việt để khởi đầu? | macOS có giọng **Linh (vi_VN)** → sinh dữ liệu tổng hợp; dữ liệu thật do người dùng thu âm qua web |

## 3. Kiến trúc

```
Trình duyệt (web/)                              FastAPI (app/)
┌──────────────────────────────┐   REST/SSE   ┌──────────────────────────────────────┐
│ Thu âm (16 kHz, cắt tự động) │ ───────────▶ │ DatasetStore: data/<nhãn>/*.wav      │
│ Huấn luyện (theo dõi tiến độ)│ ◀── SSE ──── │ JobManager: chạy train ở luồng riêng │
│ Mô hình (chỉ số, ma trận)    │              │ Trainer: YAMNet embedding + Dense    │
│ Thử trực tiếp:               │ ◀── .tflite ─│ Exporter: TFLite + metadata MediaPipe│
│   MediaPipe tasks-audio      │              │ Registry: models/<phiên bản>/         │
│ Demo: đồng hồ bấm giờ        │              │ Inference: MediaPipe AudioClassifier │
└──────────────────────────────┘              └──────────────────────────────────────┘
```

- **Lưu trữ trên đĩa** (không cần cơ sở dữ liệu):
  - `data/labels.json` + `data/samples/<nhãn>/<id>.wav` + `data/index.jsonl` (siêu dữ liệu: nguồn, phiên thu, thời điểm);
  - `models/<phiên bản>/{model.tflite, labels.txt, metrics.json}` + `models/active.json`.
- **Huấn luyện chạy nền**: một luồng, một job tại một thời điểm; tiến độ đẩy qua **Server-Sent Events**.
- **Định dạng âm thanh thống nhất**: WAV PCM16, **16 kHz, mono, 0,975 s** (15.600 mẫu, đúng cửa sổ của YAMNet).
  - Trình duyệt tự đổi tần số và mã hoá WAV, nên server không cần ffmpeg.

## 4. Pipeline học máy

1. **Lớp**: các lệnh do người dùng đặt + `_unknown_` (từ / câu khác) + `_background_` (im lặng, tiếng ồn).
2. **Tiền xử lý**: đổi về 16 kHz mono; **căn giữa phần có tiếng nói** trong cửa sổ 0,975 s (tìm đoạn năng lượng cao); chuẩn hoá biên độ.
3. **Tăng cường dữ liệu**:
   - dịch thời gian, đổi tốc độ / cao độ ±10%, đổi âm lượng;
   - trộn tiếng ồn nền (nhiễu tổng hợp + tiếng nền người dùng thu).
4. **Đặc trưng**: embedding 1024 chiều của YAMNet (trung bình theo khung). Lưu cache để không tính lại.
5. **Mô hình**: Dropout + Dense(softmax), trọng số lớp cân bằng, dừng sớm theo tập kiểm định.
6. **Đánh giá**:
   - tách tập theo **phiên thu âm** (tránh "học thuộc" cùng một lần thu);
   - độ chính xác, precision / recall từng lớp, **ma trận nhầm lẫn**;
   - **tỉ lệ kích hoạt nhầm** trên `_unknown_` / `_background_`.
7. **Xuất mô hình**: YAMNet + lớp phân loại → TFLite (input `[15600]` float32, output `[1, N]`) + metadata MediaPipe (`AudioProperties` 16 kHz / 1 kênh, file nhãn) → **chạy thử ngay bằng MediaPipe AudioClassifier** trước khi đăng ký.
8. **Nhận dạng thời gian thực (trình duyệt)**:
   - cửa sổ 0,975 s, trượt mỗi 0,25 s; chặn khi quá im lặng;
   - làm mượt điểm qua vài cửa sổ; **ngưỡng tin cậy** + **thời gian chờ** giữa hai lệnh.

## 5. API (FastAPI, có tài liệu OpenAPI tại `/docs`)

| Nhóm | Endpoint |
|---|---|
| Hệ thống | `GET /api/health`, `GET /api/info` |
| Nhãn | `GET/POST /api/labels`, `DELETE /api/labels/{id}` |
| Mẫu âm thanh | `GET /api/samples`, `POST /api/samples` (tải WAV lên), `GET /api/samples/{id}/audio`, `DELETE /api/samples/{id}`, `GET /api/dataset/stats` |
| Dữ liệu tổng hợp | `POST /api/synth` (giọng Linh, chỉ trên macOS) |
| Huấn luyện | `POST /api/train`, `GET /api/train/status`, `GET /api/train/events` (SSE), `POST /api/train/cancel` |
| Mô hình | `GET /api/models`, `GET /api/models/{v}`, `POST /api/models/{v}/activate`, `GET /api/models/{v}/model.tflite`, `DELETE /api/models/{v}` |
| Nhận dạng | `POST /api/predict` (một file / đoạn ghi âm: kết quả từng cửa sổ) |

## 6. Giao diện web

1. **Tổng quan**: tình trạng dữ liệu, mô hình đang dùng, các bước tiếp theo.
2. **Lệnh & dữ liệu**: thêm / xoá lệnh; **thu âm** (bấm giữ hoặc tự cắt theo giọng nói), nghe lại, xoá; tiến độ số mẫu từng lệnh; tạo dữ liệu tổng hợp.
3. **Huấn luyện**: chọn số epoch / tăng cường dữ liệu; theo dõi tiến độ, đường loss / accuracy trực tiếp.
4. **Mô hình**: danh sách phiên bản, chỉ số, ma trận nhầm lẫn, kích hoạt, tải `.tflite`.
5. **Thử nghiệm**: nghe micro trực tiếp bằng **MediaPipe tasks-audio trong trình duyệt** (thanh điểm từng lệnh, lịch sử lệnh); hoặc tải file lên để server chấm.
6. **Demo**: đồng hồ bấm giờ điều khiển bằng giọng nói ("bắt đầu", "dừng lại", "tiếp tục", "kết thúc").

## 7. Kiểm thử

- **Đơn vị**: xử lý âm thanh (đổi tần số, căn giữa, WAV), tăng cường dữ liệu, kho dữ liệu, chia tập theo phiên, registry.
- **API**: `TestClient` cho toàn bộ endpoint (thư mục dữ liệu tạm).
- **Tích hợp**: train nhỏ trên dữ liệu tổng hợp → xuất → **MediaPipe AudioClassifier** nhận đúng.
- **Giao diện**: chạy trình duyệt tự động kiểm tra các trang chính, thu âm giả lập, thử trực tiếp với âm thanh giả lập.

## 8. Các mốc

| Mốc | Nội dung |
|---|---|
| M0 | Khung dự án: cấu trúc, cấu hình, môi trường, README |
| M1 | Lõi âm thanh + kho dữ liệu + API nhãn / mẫu (+ test) |
| M2 | Sinh dữ liệu tổng hợp (giọng Linh) |
| M3 | Huấn luyện + đánh giá + xuất TFLite có metadata + registry + job nền / SSE (+ test tích hợp) |
| M4 | Nhận dạng phía server (MediaPipe Python) |
| M5 | Giao diện web: thu âm, huấn luyện, mô hình, thử trực tiếp (MediaPipe web), demo |
| M6 | Kiểm thử toàn bộ, đo chất lượng, README + ảnh chụp màn hình |

## 9. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Dữ liệu tổng hợp chỉ có **một giọng** (Linh), không đại diện giọng thật | Dùng để khởi động và kiểm thử; giao diện hướng dẫn thu ≥ 20 mẫu / lệnh, nhiều phiên, nhiều người |
| YAMNet không chuyên cho tiếng nói | Tăng cường dữ liệu, lớp `_unknown_` đủ đa dạng, ngưỡng + làm mượt; đo tỉ lệ kích hoạt nhầm |
| Kích hoạt nhầm khi đang nói chuyện | Ngưỡng tin cậy, cần 2 cửa sổ liên tiếp, thời gian chờ, chặn khi im lặng |
| Tần số micro khác nhau (44,1 / 48 kHz) | Trình duyệt đổi về 16 kHz trước khi gửi; MediaPipe tự đổi tần số khi nhận dạng |
| Mô hình ~13 MB (YAMNet bên trong) | Lượng tử hoá dynamic-range nếu MediaPipe chạy đúng (kiểm tra bằng test) |

## Kết quả triển khai (01/12/2026)

- Embedding YAMNet + Dense chỉ đạt khoảng 90% → **chuyển mặc định sang CNN trên log-mel** của YAMNet (98%). Model nhỏ hơn nhiều (0,17 MB so với 12,9 MB), vì phần YAMNet không dùng tới bị cắt khi chuyển đổi.
- Lỗi “ranh giới giữa hai từ” (cửa sổ chứa nửa “xin chào” và nửa “kết thúc” bị đoán thành “tiếp tục”) → làm mượt 2 cửa sổ (server giống trình duyệt) + tăng cường “mảnh lệnh → từ khác”.
- Mô hình chỉ học giọng tổng hợp nhận 0/44 giọng thật → chia tập riêng cho giọng thật / tổng hợp, thêm chỉ số `real_accuracy` và cảnh báo khi giọng thật chỉ có ở một số nhãn.

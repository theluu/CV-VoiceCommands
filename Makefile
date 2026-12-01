PY ?= python

.PHONY: run dev test test-all synth

run:            ## chạy server: http://localhost:8050
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8050

dev:            ## chạy server, tự nạp lại khi sửa code
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8050 --reload --reload-dir app

test:           ## test nhanh (không train thật)
	$(PY) -m pytest -m "not slow" -q

test-all:       ## toàn bộ test, gồm train + MediaPipe (cần mạng lần đầu để tải YAMNet)
	$(PY) -m pytest -q

synth:          ## tạo dữ liệu tổng hợp bằng giọng Linh (macOS)
	$(PY) -m scripts.bootstrap

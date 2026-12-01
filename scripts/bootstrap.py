"""Tạo nhanh một mô hình chạy được ngay: sinh dữ liệu giọng Linh (macOS) rồi huấn luyện.

    python -m scripts.bootstrap [--per-label 30] [--epochs 80]
"""
import argparse
import sys

from app.config import get_settings
from app.core import synth, trainer
from app.core.dataset import DatasetStore
from app.core.registry import ModelRegistry
from app.schemas import TrainRequest


class _Print:
    def emit(self, type_, **k):
        if type_ in ("stage", "log", "done") or (type_ == "epoch" and k["epoch"] % 10 == 0):
            print(f"[{type_}] {k.get('message', '')}", flush=True)

    def check(self):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-label", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    cfg = get_settings()
    store = DatasetStore(cfg.data_dir)
    if not synth.tts_available():
        print("Cần macOS (lệnh 'say' với giọng Linh) để sinh dữ liệu tổng hợp.", file=sys.stderr)
        return 1
    print(synth.generate(store, cfg, _Print(), per_label=a.per_label))
    res = trainer.train(store, ModelRegistry(cfg.models_dir), cfg, TrainRequest(epochs=a.epochs), _Print())
    print(f"Mô hình {res['version']}: {res['metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

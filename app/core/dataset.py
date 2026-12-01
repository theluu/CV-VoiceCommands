"""Kho dữ liệu trên đĩa: nhãn (lệnh) + mẫu âm thanh WAV + chỉ mục JSON."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

UNKNOWN, BACKGROUND = "_unknown_", "_background_"
SYSTEM_LABELS = [
    {"id": UNKNOWN, "name": "Từ khác", "kind": "unknown",
     "phrases": ["xin chào", "cảm ơn", "một hai ba", "hôm nay trời đẹp", "ăn cơm chưa", "đi chơi", "bắt tay",
                 "dừng chân", "tiếp theo", "kết bạn", "chúc ngủ ngon", "bật đèn", "mở cửa", "vâng", "không"]},
    {"id": BACKGROUND, "name": "Tiếng nền", "kind": "background", "phrases": []},
]
DEFAULT_COMMANDS = [("bắt đầu", "bat_dau"), ("dừng lại", "dung_lai"), ("tiếp tục", "tiep_tuc"), ("kết thúc", "ket_thuc")]


def slugify(text: str) -> str:
    """'Bắt đầu' → 'bat_dau' (dùng làm id nhãn và tên thư mục)."""
    s = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "lenh"


@dataclass
class Sample:
    id: str
    label: str
    source: str                 # record | upload | synth
    session: str                # phiên thu (để chia tập theo phiên)
    created: float = field(default_factory=time.time)
    dbfs: float = 0.0
    peak_dbfs: float = 0.0
    note: str = ""


class DatasetError(ValueError):
    pass


class DatasetStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.samples_dir = self.root / "samples"
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._labels_path = self.root / "labels.json"
        self._index_path = self.root / "samples.json"
        if not self._labels_path.exists():
            labels = SYSTEM_LABELS + [{"id": i, "name": n, "kind": "command", "phrases": [n]} for n, i in DEFAULT_COMMANDS]
            self._write(self._labels_path, labels)
        if not self._index_path.exists():
            self._write(self._index_path, [])

    # ---- ghi file an toàn: ghi ra file tạm rồi đổi tên
    @staticmethod
    def _write(path: Path, obj) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _read(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    # ---- nhãn
    def labels(self) -> list[dict]:
        with self._lock:
            return self._read(self._labels_path)

    def label(self, label_id: str) -> dict:
        for lb in self.labels():
            if lb["id"] == label_id:
                return lb
        raise DatasetError(f"Không có nhãn '{label_id}'")

    def add_label(self, name: str, phrases: list[str] | None = None) -> dict:
        name = name.strip()
        if not name:
            raise DatasetError("Tên lệnh không được rỗng")
        with self._lock:
            labels = self.labels()
            lid = slugify(name)
            if any(lb["id"] == lid for lb in labels):
                raise DatasetError(f"Lệnh '{name}' đã tồn tại")
            lb = {"id": lid, "name": name, "kind": "command", "phrases": phrases or [name]}
            labels.append(lb)
            self._write(self._labels_path, labels)
            return lb

    def delete_label(self, label_id: str) -> int:
        with self._lock:
            lb = self.label(label_id)
            if lb["kind"] != "command":
                raise DatasetError("Không xoá được nhãn hệ thống")
            removed = [s for s in self.samples() if s["label"] == label_id]
            for s in removed:
                self._wav_path(s["label"], s["id"]).unlink(missing_ok=True)
            self._write(self._index_path, [s for s in self.samples() if s["label"] != label_id])
            self._write(self._labels_path, [x for x in self.labels() if x["id"] != label_id])
            return len(removed)

    def command_ids(self) -> list[str]:
        return [lb["id"] for lb in self.labels() if lb["kind"] == "command"]

    def class_ids(self) -> list[str]:
        """Thứ tự lớp của mô hình: tiếng nền, từ khác, rồi các lệnh."""
        return [BACKGROUND, UNKNOWN] + self.command_ids()

    # ---- mẫu
    def _wav_path(self, label: str, sid: str) -> Path:
        return self.samples_dir / label / f"{sid}.wav"

    def samples(self, label: str | None = None) -> list[dict]:
        with self._lock:
            items = self._read(self._index_path)
        return [s for s in items if label is None or s["label"] == label]

    def add_sample(self, label: str, wav: bytes, *, source: str, session: str, dbfs: float, peak_dbfs: float, note: str = "") -> dict:
        self.label(label)                       # kiểm tra nhãn tồn tại
        with self._lock:
            s = Sample(id=uuid.uuid4().hex[:12], label=label, source=source, session=session or "default", dbfs=dbfs, peak_dbfs=peak_dbfs, note=note)
            p = self._wav_path(label, s.id)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(wav)
            items = self.samples()
            items.append(asdict(s))
            self._write(self._index_path, items)
            return asdict(s)

    def sample(self, sid: str) -> dict:
        for s in self.samples():
            if s["id"] == sid:
                return s
        raise DatasetError(f"Không có mẫu '{sid}'")

    def sample_path(self, sid: str) -> Path:
        s = self.sample(sid)
        return self._wav_path(s["label"], s["id"])

    def delete_sample(self, sid: str) -> None:
        with self._lock:
            s = self.sample(sid)
            self._wav_path(s["label"], sid).unlink(missing_ok=True)
            self._write(self._index_path, [x for x in self.samples() if x["id"] != sid])

    def delete_by_source(self, source: str) -> int:
        with self._lock:
            gone = [s for s in self.samples() if s["source"] == source]
            for s in gone:
                self._wav_path(s["label"], s["id"]).unlink(missing_ok=True)
            self._write(self._index_path, [s for s in self.samples() if s["source"] != source])
            return len(gone)

    def stats(self) -> dict:
        items = self.samples()
        by_label = {lb["id"]: {"total": 0, "record": 0, "upload": 0, "synth": 0, "sessions": set()} for lb in self.labels()}
        for s in items:
            d = by_label.setdefault(s["label"], {"total": 0, "record": 0, "upload": 0, "synth": 0, "sessions": set()})
            d["total"] += 1
            d[s["source"]] = d.get(s["source"], 0) + 1
            d["sessions"].add(s["session"])
        for d in by_label.values():
            d["sessions"] = len(d["sessions"])
        return {"total": len(items), "labels": by_label}

"""Quản lý các phiên bản mô hình đã huấn luyện: models/<phiên bản>/{model.tflite, labels.txt, info.json}."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path


class RegistryError(ValueError):
    pass


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._active = self.root / "active.json"

    def next_version(self) -> str:
        n = 1 + max([int(p.name[1:4]) for p in self.root.glob("v[0-9][0-9][0-9]*") if p.is_dir()] or [0])
        return f"v{n:03d}-{time.strftime('%Y%m%d-%H%M%S')}"

    def save(self, version: str, tflite: bytes, labels: list[dict], info: dict, activate: bool = True) -> dict:
        d = self.root / version
        d.mkdir(parents=True, exist_ok=False)
        (d / "model.tflite").write_bytes(tflite)
        (d / "labels.txt").write_text("\n".join(l["id"] for l in labels) + "\n", encoding="utf-8")
        info = {"version": version, "created": time.time(), "size_bytes": len(tflite), "labels": labels, **info}
        (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        if activate or not self.active():
            self.activate(version)
        return info

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.glob("v*"), reverse=True):
            if (d / "info.json").exists():
                info = json.loads((d / "info.json").read_text(encoding="utf-8"))
                info.pop("history", None)
                info.pop("confusion", None)
                out.append(info)
        return out

    def get(self, version: str) -> dict:
        p = self.root / version / "info.json"
        if not p.exists():
            raise RegistryError(f"Không có mô hình '{version}'")
        return json.loads(p.read_text(encoding="utf-8"))

    def model_path(self, version: str) -> Path:
        p = self.root / version / "model.tflite"
        if not p.exists():
            raise RegistryError(f"Không có mô hình '{version}'")
        return p

    def active(self) -> str | None:
        if not self._active.exists():
            return None
        v = json.loads(self._active.read_text())["version"]
        return v if (self.root / v / "model.tflite").exists() else None

    def activate(self, version: str) -> None:
        self.model_path(version)
        tmp = self._active.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": version}))
        os.replace(tmp, self._active)

    def delete(self, version: str) -> None:
        if version == self.active():
            raise RegistryError("Không xoá được mô hình đang dùng; hãy kích hoạt mô hình khác trước")
        d = self.root / version
        if not d.exists():
            raise RegistryError(f"Không có mô hình '{version}'")
        shutil.rmtree(d)

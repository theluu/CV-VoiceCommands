"""Sinh dữ liệu tổng hợp để khởi động: giọng Linh (tiếng Việt, macOS) đọc lệnh / câu khác + tiếng nền nhân tạo."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .audio import center_clip, dbfs, peak_dbfs, read_audio, resample, to_wav_bytes
from .dataset import BACKGROUND, UNKNOWN, DatasetStore
from .jobs import JobContext

RATES = [120, 140, 160, 180, 200, 220, 240, 260]          # tốc độ đọc (từ/phút)
OTHER_VOICES = ["Samantha", "Daniel", "Karen", "Moira"]  # giọng tiếng Anh cho lớp "từ khác"
EN_WORDS = ["hello", "stop", "start", "okay", "music", "coffee", "weather", "phone", "seven", "window", "banana", "computer"]


def tts_available() -> bool:
    return platform.system() == "Darwin" and shutil.which("say") is not None


def say(text: str, voice: str, rate: int, sr: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        aiff = os.path.join(d, "a.aiff")
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", aiff, text], check=True, capture_output=True, timeout=30)
        x, src = read_audio(open(aiff, "rb").read())
    return resample(x, src, sr)


def noise(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(0, 1, n)
    if kind == "white":
        x = w
    elif kind in ("pink", "brown"):
        f = np.fft.rfftfreq(n); f[0] = f[1]
        spec = np.fft.rfft(w) / (np.sqrt(f) if kind == "pink" else f)
        x = np.fft.irfft(spec, n)
    elif kind == "hum":           # tiếng ù điện 50 Hz + hài
        t = np.arange(n) / 16000
        x = sum(np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6)) / k for k in (1, 2, 3, 4)) + 0.1 * w
    else:                          # im lặng gần như tuyệt đối
        x = 0.01 * w
    x = x / (np.abs(x).max() + 1e-9)
    return (x * rng.uniform(0.002, 0.15)).astype(np.float32)


def generate(store: DatasetStore, cfg, ctx: JobContext | None, labels: list[str] | None = None, per_label: int = 30, replace: bool = True) -> dict:
    if not tts_available():
        raise RuntimeError("Cần macOS (lệnh 'say' với giọng Linh) để sinh dữ liệu tổng hợp")
    rng = np.random.default_rng(0)
    if replace:
        removed = store.delete_by_source("synth")
        if ctx: ctx.emit("log", message=f"Đã xoá {removed} mẫu tổng hợp cũ")
    all_labels = {lb["id"]: lb for lb in store.labels()}
    targets = labels or list(all_labels)
    jobs = []                                            # (nhãn, văn bản, giọng, tốc độ) hoặc (nhãn, 'noise', kiểu)
    for lid in targets:
        lb = all_labels[lid]
        for i in range(per_label):
            if lid == BACKGROUND:
                jobs.append((lid, "noise", ["white", "pink", "brown", "hum", "silence"][i % 5], 0))
            elif lid == UNKNOWN:
                if i % 3 == 2:   # một phần ba là tiếng Anh, giọng khác
                    jobs.append((lid, rng.choice(EN_WORDS), OTHER_VOICES[i % len(OTHER_VOICES)], int(rng.choice(RATES))))
                else:
                    jobs.append((lid, lb["phrases"][i % len(lb["phrases"])], cfg.tts_voice, int(rng.choice(RATES))))
            else:
                phrases = lb["phrases"] or [lb["name"]]
                jobs.append((lid, phrases[i % len(phrases)], cfg.tts_voice, RATES[i % len(RATES)]))

    def make(job):
        lid, text, voice, rate = job
        if text == "noise":
            x = noise(voice, cfg.clip_samples, np.random.default_rng(abs(hash(job)) % 2**32))
        else:
            x = center_clip(say(text, voice, rate, cfg.sample_rate), cfg.clip_samples, cfg.sample_rate)
        return lid, x, (f"{voice}@{rate}" if text != "noise" else voice), text

    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for lid, x, sess, text in pool.map(make, jobs):
            if ctx: ctx.check()
            store.add_sample(lid, to_wav_bytes(x, cfg.sample_rate), source="synth", session=f"synth-{sess}",
                             dbfs=round(dbfs(x), 1), peak_dbfs=round(peak_dbfs(x), 1), note=text)
            done += 1
            if ctx and (done % 5 == 0 or done == len(jobs)):
                ctx.emit("progress", progress=done / len(jobs), message=f"Đã tạo {done}/{len(jobs)} mẫu")
    return {"created": done}
